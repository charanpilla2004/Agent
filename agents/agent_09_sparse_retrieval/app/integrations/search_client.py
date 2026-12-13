"""Search Engine Client Abstraction: Local Persisted Okapi BM25 Engine & Elasticsearch/OpenSearch HTTP Client."""
import math
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple
import httpx
from sqlalchemy.orm import Session

from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import SparseAuthorizationContext, SparseRetrievalPreferences
from agents.agent_09_sparse_retrieval.app.core.config import settings
from agents.agent_09_sparse_retrieval.app.core.exceptions import SearchBackendUnavailableError
from agents.agent_09_sparse_retrieval.app.nlp.boolean_parser import SafeBooleanQueryParser
from agents.agent_09_sparse_retrieval.app.nlp.query_analyzer import AnalyzedSparseQuery
from agents.agent_09_sparse_retrieval.app.nlp.terminology import TerminologyManager
from agents.agent_09_sparse_retrieval.app.nlp.tokenizer import LexicalTokenizer
from database.models import SparseDocumentModel


class SparseSearchBackendProtocol(Protocol):
    def health_check(self) -> Dict[str, Any]: ...
    def ensure_index(self, index_name: str) -> bool: ...
    def search(
        self,
        db: Session,
        *,
        index_name: str,
        scope: SparseAuthorizationContext,
        analyzed_query: AnalyzedSparseQuery,
        preferences: SparseRetrievalPreferences,
        metadata_filters: Dict[str, Any],
        document_filters: List[str],
        top_k: int,
    ) -> List[Dict[str, Any]]: ...


class ElasticsearchOpenSearchClient:
    """Production HTTP REST client for Elasticsearch 8.x / OpenSearch 2.x supporting TLS, Auth, Aliases & BM25 DSL."""

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        api_key: Optional[str] = None,
        tls_verify: bool = True,
        timeout: float = 5.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.base_url = (base_url or settings.SEARCH_ENGINE_URL or "").rstrip("/")
        self.timeout = timeout
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key or settings.SEARCH_ENGINE_API_KEY:
            headers["Authorization"] = f"ApiKey {api_key or settings.SEARCH_ENGINE_API_KEY}"
        auth = None
        if (username or settings.SEARCH_ENGINE_USERNAME) and (password or settings.SEARCH_ENGINE_PASSWORD):
            auth = (username or settings.SEARCH_ENGINE_USERNAME, password or settings.SEARCH_ENGINE_PASSWORD)
        verify: Any = settings.SEARCH_ENGINE_CA_CERT if settings.SEARCH_ENGINE_CA_CERT else tls_verify
        self._client = httpx.Client(
            base_url=self.base_url or "http://localhost:9200",
            headers=headers,
            auth=auth,
            verify=verify,
            timeout=self.timeout,
            transport=transport,
        )

    def health_check(self) -> Dict[str, Any]:
        if not self.base_url:
            return {"connected": False, "reason": "SEARCH_ENGINE_URL not configured"}
        try:
            resp = self._client.get("/_cluster/health")
            resp.raise_for_status()
            data = resp.json()
            return {"connected": True, "status": data.get("status", "unknown"), "cluster": data.get("cluster_name")}
        except Exception as exc:
            return {"connected": False, "error": str(exc)}

    @staticmethod
    def build_index_mapping_payload(k1: float = 1.5, b: float = 0.75) -> Dict[str, Any]:
        """Generates configurable BM25 index settings, custom analyzers & multi-field mappings."""
        return {
            "settings": {
                "index": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "similarity": {"rag_bm25": {"type": "BM25", "k1": k1, "b": b}},
                },
                "analysis": {
                    "analyzer": {
                        "rag_text": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "asciifolding"],
                        },
                        "rag_identifier": {
                            "type": "custom",
                            "tokenizer": "keyword",
                            "filter": ["uppercase"],
                        },
                    }
                },
            },
            "mappings": {
                "properties": {
                    "tenant_id": {"type": "keyword"},
                    "document_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "parent_chunk_id": {"type": "keyword"},
                    "knowledge_base_id": {"type": "keyword"},
                    "domain": {"type": "keyword"},
                    "document_type": {"type": "keyword"},
                    "department": {"type": "keyword"},
                    "language": {"type": "keyword"},
                    "document_status": {"type": "keyword"},
                    "document_version": {"type": "integer"},
                    "is_active": {"type": "boolean"},
                    "sensitivity_level": {"type": "keyword"},
                    "allowed_roles": {"type": "keyword"},
                    "allowed_group_ids": {"type": "keyword"},
                    "effective_date": {"type": "date", "format": "strict_date_optional_time||yyyy-MM-dd"},
                    "content_hash": {"type": "keyword"},
                    "exact_identifier_tokens": {"type": "keyword", "analyzer": "rag_identifier"},
                    "title": {"type": "text", "analyzer": "rag_text", "similarity": "rag_bm25"},
                    "section_heading": {"type": "text", "analyzer": "rag_text", "similarity": "rag_bm25"},
                    "keywords_text": {"type": "text", "analyzer": "rag_text", "similarity": "rag_bm25"},
                    "body": {"type": "text", "analyzer": "rag_text", "similarity": "rag_bm25", "term_vector": "with_positions_offsets"},
                }
            },
        }

    def ensure_index(self, index_name: str, *, alias_name: Optional[str] = None) -> bool:
        try:
            head = self._client.head(f"/{index_name}")
            if head.status_code == 404:
                put_resp = self._client.put(
                    f"/{index_name}",
                    json=self.build_index_mapping_payload(settings.BM25_K1, settings.BM25_B),
                )
                put_resp.raise_for_status()
                if alias_name:
                    self._client.post(
                        "/_aliases",
                        json={"actions": [{"add": {"index": index_name, "alias": alias_name}}]},
                    )
            return True
        except Exception as exc:
            raise SearchBackendUnavailableError(f"Search index initialization failed: {exc}") from exc

    @staticmethod
    def build_search_dsl(
        *,
        scope: SparseAuthorizationContext,
        analyzed_query: AnalyzedSparseQuery,
        preferences: SparseRetrievalPreferences,
        metadata_filters: Dict[str, Any],
        document_filters: List[str],
        top_k: int,
    ) -> Dict[str, Any]:
        """Builds a strict parameterized BM25 + Phrase + Exact Identifier + Mandatory Pre-Filter DSL."""
        filters: List[Dict[str, Any]] = [
            {"term": {"tenant_id": scope.tenant_id}},
            {"term": {"is_active": True}},
        ]
        if scope.authorized_knowledge_base_ids:
            filters.append({"terms": {"knowledge_base_id": list(scope.authorized_knowledge_base_ids)}})
        if document_filters:
            filters.append({"terms": {"document_id": document_filters}})
        if scope.explicit_deny_document_ids:
            must_not = [{"terms": {"document_id": list(scope.explicit_deny_document_ids)}}]
        else:
            must_not = []

        for k, v in (metadata_filters or {}).items():
            if k in {"tenant_id", "is_active"}:
                continue
            if k in settings.ALLOWLISTED_FILTER_FIELDS and isinstance(v, (str, int, bool)):
                filters.append({"term": {k: v}})

        should_clauses: List[Dict[str, Any]] = [
            {
                "multi_match": {
                    "query": analyzed_query.normalized.normalized_query,
                    "fields": [
                        f"title^{settings.FIELD_BOOST_TITLE}",
                        f"section_heading^{settings.FIELD_BOOST_HEADING}",
                        f"keywords_text^{settings.FIELD_BOOST_KEYWORDS}",
                        f"body^{settings.FIELD_BOOST_BODY}",
                    ],
                    "type": "best_fields",
                }
            }
        ]
        for ident in analyzed_query.identifiers:
            should_clauses.append(
                {
                    "term": {
                        "exact_identifier_tokens": {
                            "value": ident.normalized,
                            "boost": settings.EXACT_IDENTIFIER_BOOST,
                        }
                    }
                }
            )
        if preferences.phrase_matching:
            for ph in analyzed_query.phrases:
                should_clauses.append(
                    {
                        "match_phrase": {
                            "body": {
                                "query": ph,
                                "slop": preferences.phrase_slop,
                                "boost": settings.PHRASE_MATCH_BOOST,
                            }
                        }
                    }
                )

        return {
            "size": top_k,
            "query": {
                "bool": {
                    "filter": filters,
                    "must_not": must_not,
                    "should": should_clauses,
                    "minimum_should_match": 1,
                }
            },
        }

    def bulk_index(self, index_name: str, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not docs:
            return {"indexed": 0, "errors": False}
        lines: List[str] = []
        import json as _json
        for d in docs:
            doc_id = f"{d['tenant_id']}:{d['document_id']}:{d['document_version']}:{d['chunk_id']}"
            lines.append(_json.dumps({"index": {"_index": index_name, "_id": doc_id}}))
            lines.append(_json.dumps(d))
        ndjson = "\n".join(lines) + "\n"
        resp = self._client.post("/_bulk", content=ndjson, headers={"Content-Type": "application/x-ndjson"})
        resp.raise_for_status()
        data = resp.json()
        return {"indexed": len(docs), "errors": bool(data.get("errors", False))}

    def delete_by_document(self, index_name: str, *, tenant_id: str, document_id: str) -> int:
        resp = self._client.post(
            f"/{index_name}/_delete_by_query",
            json={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"tenant_id": tenant_id}},
                            {"term": {"document_id": document_id}},
                        ]
                    }
                }
            },
        )
        resp.raise_for_status()
        return int(resp.json().get("deleted", 0))

    def search(
        self,
        db: Session,
        *,
        index_name: str,
        scope: SparseAuthorizationContext,
        analyzed_query: AnalyzedSparseQuery,
        preferences: SparseRetrievalPreferences,
        metadata_filters: Dict[str, Any],
        document_filters: List[str],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        dsl = self.build_search_dsl(
            scope=scope,
            analyzed_query=analyzed_query,
            preferences=preferences,
            metadata_filters=metadata_filters,
            document_filters=document_filters,
            top_k=top_k,
        )
        try:
            resp = self._client.post(f"/{index_name}/_search", json=dsl)
            resp.raise_for_status()
            hits = (resp.json().get("hits") or {}).get("hits") or []
        except httpx.TimeoutException as exc:
            raise SearchBackendUnavailableError(f"Search request timed out: {exc}", timed_out=True) from exc
        except Exception as exc:
            raise SearchBackendUnavailableError(f"Search backend error: {exc}") from exc

        results: List[Dict[str, Any]] = []
        for idx, h in enumerate(hits, start=1):
            src = h.get("_source") or {}
            score = float(h.get("_score") or 0.0)
            results.append(
                {
                    "record": src,
                    "bm25_raw": round(score, 6),
                    "ranking_score": round(score, 6),
                    "matched_terms": analyzed_query.search_terms,
                    "identifier_matches": [],
                    "exact_keyword_match": False,
                    "exact_identifier_match": False,
                    "phrase_match": False,
                    "proximity_match": False,
                    "title_match": False,
                    "heading_match": False,
                    "fuzzy_match_used": False,
                    "boolean_satisfied": True,
                    "matched_field_boosts": {},
                    "lexical_rank": idx,
                }
            )
        return results


class LocalBM25SearchEngine:
    """Persistent SQLite-backed Okapi BM25 + Positional Phrase/Proximity + Exact Identifier Search Engine."""

    def health_check(self) -> Dict[str, Any]:
        return {"connected": True, "backend": "local_bm25", "status": "green"}

    def ensure_index(self, index_name: str) -> bool:
        return True

    @staticmethod
    def _has_phrase_match(
        positions_map: Dict[str, List[int]],
        phrase_tokens: List[str],
        slop: int,
    ) -> bool:
        if not phrase_tokens:
            return False
        if len(phrase_tokens) == 1:
            return phrase_tokens[0] in positions_map
        first_positions = positions_map.get(phrase_tokens[0], [])
        if not first_positions:
            return False
        for start_p in first_positions:
            prev_p = start_p
            matched_all = True
            for tok in phrase_tokens[1:]:
                cand_positions = positions_map.get(tok, [])
                # Word order preserved; gap allowed <= 1 + slop
                next_p = next((p for p in cand_positions if prev_p < p <= prev_p + 1 + slop), None)
                if next_p is None:
                    matched_all = False
                    break
                prev_p = next_p
            if matched_all:
                return True
        return False

    @staticmethod
    def _has_proximity_match(
        positions_map: Dict[str, List[int]],
        terms: List[str],
        max_span: int,
    ) -> bool:
        if len(terms) < 2:
            return False
        seq = [t for t in terms if t in positions_map]
        if len(seq) < 2:
            return False
        # Ordered minimum span across query content terms present in doc
        first = seq[0]
        for p0 in positions_map[first]:
            cur = p0
            ok = True
            for nxt in seq[1:]:
                nxt_pos = next((p for p in positions_map[nxt] if p > cur and (p - p0) <= max_span), None)
                if nxt_pos is None:
                    ok = False
                    break
                cur = nxt_pos
            if ok:
                return True
        return False

    def search(
        self,
        db: Session,
        *,
        index_name: str,
        scope: SparseAuthorizationContext,
        analyzed_query: AnalyzedSparseQuery,
        preferences: SparseRetrievalPreferences,
        metadata_filters: Dict[str, Any],
        document_filters: List[str],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Executes mandatory SQL pre-filtering BEFORE Okapi BM25 & exact signal scoring."""
        q = db.query(SparseDocumentModel).filter(
            SparseDocumentModel.index_name == index_name,
            SparseDocumentModel.tenant_id == scope.tenant_id,
            SparseDocumentModel.is_active.is_(True),
            SparseDocumentModel.document_status != "DELETED",
        )

        # Mandatory pre-filters for KB, authorized documents & explicit deny
        if scope.authorized_knowledge_base_ids:
            q = q.filter(SparseDocumentModel.knowledge_base_id.in_(list(scope.authorized_knowledge_base_ids)))
        if scope.authorized_document_ids:
            q = q.filter(SparseDocumentModel.document_id.in_(list(scope.authorized_document_ids)))
        if scope.explicit_deny_document_ids:
            q = q.filter(~SparseDocumentModel.document_id.in_(list(scope.explicit_deny_document_ids)))
        if document_filters:
            q = q.filter(SparseDocumentModel.document_id.in_(document_filters))

        # Allowlisted structured metadata pre-filters
        for key, val in (metadata_filters or {}).items():
            if val is None or key not in settings.ALLOWLISTED_FILTER_FIELDS:
                continue
            col = getattr(SparseDocumentModel, key, None)
            if col is None:
                continue
            if isinstance(val, (str, int, bool)):
                q = q.filter(col == val)
            elif isinstance(val, list) and val:
                q = q.filter(col.in_(val))
            elif isinstance(val, dict):
                if "gte" in val and val["gte"] is not None:
                    q = q.filter(col >= val["gte"])
                if "lte" in val and val["lte"] is not None:
                    q = q.filter(col <= val["lte"])
                if "eq" in val and val["eq"] is not None:
                    q = q.filter(col == val["eq"])
                if "in" in val and val["in"]:
                    q = q.filter(col.in_(val["in"]))

        # Structured unambiguous query date range filtering only if no dates omitted in filters
        docs: List[SparseDocumentModel] = q.all()
        if not docs:
            return []

        # Fail-closed document ACL pre-evaluation before scoring
        from agents.agent_09_sparse_retrieval.app.services.security_filter import SparseSecurityFilter
        eligible_docs = [d for d in docs if SparseSecurityFilter.is_record_authorized(scope, d)]
        if not eligible_docs:
            return []

        n_docs = len(eligible_docs)
        field_weights = {
            "title": settings.FIELD_BOOST_TITLE,
            "section_heading": settings.FIELD_BOOST_HEADING,
            "keywords": settings.FIELD_BOOST_KEYWORDS,
            "body": settings.FIELD_BOOST_BODY,
        }

        # Average field lengths across authorized corpus slice
        avgdl: Dict[str, float] = {}
        for fname in field_weights:
            total_len = sum(int((d.field_lengths or {}).get(fname, 0)) for d in eligible_docs)
            avgdl[fname] = max(1.0, total_len / n_docs)

        base_terms = analyzed_query.search_terms
        expanded_terms = (
            list(analyzed_query.terminology.expanded_terms)
            if (preferences.synonym_expansion and analyzed_query.terminology)
            else []
        )
        # Flatten multi-word synonym phrases into component searchable tokens as lower-weight expansion terms
        expansion_tokens: List[str] = []
        for exp in expanded_terms:
            expansion_tokens.extend(LexicalTokenizer.tokenize(exp, lowercase=True))

        # Selective fuzzy matches on vocabulary (strictly excluding identifiers/numbers/short terms)
        vocab: set[str] = set()
        if preferences.fuzzy_matching:
            for d in eligible_docs:
                for fmap in (d.field_positions or {}).values():
                    vocab.update(fmap.keys())

        protected_strs = analyzed_query.identifier_values + [a.original for a in analyzed_query.entities.amounts]
        fuzzy_map: Dict[str, List[str]] = {}
        if preferences.fuzzy_matching:
            for t in base_terms:
                fmatches = TerminologyManager.find_fuzzy_matches(t, vocab, protected_terms=protected_strs)
                if fmatches:
                    fuzzy_map[t] = fmatches

        all_bm25_terms = list(dict.fromkeys(base_terms + expansion_tokens + [m for ms in fuzzy_map.values() for m in ms]))

        # Compute corpus document frequency df(t) per term across combined fields
        df: Dict[str, int] = {t: 0 for t in all_bm25_terms}
        for d in eligible_docs:
            fpos = d.field_positions or {}
            doc_vocab: set[str] = set()
            for fmap in fpos.values():
                doc_vocab.update(fmap.keys())
            for t in all_bm25_terms:
                if t in doc_vocab:
                    df[t] += 1

        k1 = settings.BM25_K1
        b = settings.BM25_B
        scored: List[Dict[str, Any]] = []

        q_id_objs = analyzed_query.identifiers
        q_amounts = analyzed_query.entities.amounts
        q_dates = [dt for dt in analyzed_query.entities.dates if dt.iso and not dt.ambiguous]

        for d in eligible_docs:
            fpos = d.field_positions or {}
            flens = d.field_lengths or {}
            doc_all_tokens: set[str] = set()
            for fmap in fpos.values():
                doc_all_tokens.update(fmap.keys())

            combined_text_lower = " ".join([d.title or "", d.section_heading or "", d.keywords_text or "", d.body or ""]).lower()

            # Boolean filter evaluation (AND / OR / NOT) when boolean syntax present
            bool_ok = True
            if preferences.boolean_mode and analyzed_query.has_boolean_ops and analyzed_query.boolean_ast is not None:
                bool_ok = SafeBooleanQueryParser.evaluate(
                    analyzed_query.boolean_ast,
                    doc_text_lower=combined_text_lower,
                    doc_tokens=doc_all_tokens,
                )
                if not bool_ok:
                    continue

            # 1. Pure Multi-Field Okapi BM25 Score (preserved independently)
            bm25_raw = 0.0
            matched_terms: List[str] = []
            matched_field_boosts: Dict[str, float] = {}
            fuzzy_used = False

            for t in all_bm25_terms:
                n_df = df.get(t, 0)
                if n_df == 0:
                    continue
                idf = math.log(((n_df if False else (n_docs - n_df + 0.5)) / (n_df + 0.5)) + 1.0)
                term_weight_mul = 1.0 if t in base_terms else 0.55  # Lower weight for expanded synonyms / fuzzy variants
                term_hit = False
                for fname, fw in field_weights.items():
                    positions = (fpos.get(fname) or {}).get(t)
                    if not positions:
                        continue
                    tf = len(positions)
                    dl = max(1, int(flens.get(fname, tf)))
                    bm25_f = idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl[fname]))))
                    contrib = fw * term_weight_mul * bm25_f
                    bm25_raw += contrib
                    matched_field_boosts[fname] = round(matched_field_boosts.get(fname, 0.0) + contrib, 4)
                    term_hit = True
                if term_hit:
                    matched_terms.append(t)
                    if t not in base_terms and any(t in ms for ms in fuzzy_map.values()):
                        fuzzy_used = True

            # 2. Exact Identifier Match (7.2 vs 7.20 vs 7.2.1; EMP-001 vs EMP-1; strict boundary!)
            doc_id_tokens = set(d.exact_identifier_tokens or [])
            doc_id_low_map = {tok.lower(): tok for tok in doc_id_tokens}
            id_matches: List[str] = []
            exact_id_match = False
            ocr_id_match = False
            parent_clause_hit = False

            for qid_obj in q_id_objs:
                # Strict exact canonical check
                if qid_obj.normalized in doc_id_tokens or qid_obj.original in doc_id_tokens:
                    exact_id_match = True
                    id_matches.append(qid_obj.original)
                elif qid_obj.normalized.lower() in doc_id_low_map:
                    exact_id_match = True
                    id_matches.append(qid_obj.original)
                else:
                    # Check controlled OCR variant match only if exact failed
                    for ocr_v in qid_obj.ocr_variants:
                        if ocr_v in doc_id_tokens or ocr_v.lower() in doc_id_low_map:
                            ocr_id_match = True
                            id_matches.append(f"{qid_obj.original}~ocr:{ocr_v}")
                    # Hierarchical child -> parent clause match if child asked
                    if qid_obj.parent_clause and qid_obj.parent_clause in doc_id_tokens:
                        parent_clause_hit = True

            # 3. Currency-strict Amount Match & Date Match
            amount_boost = 0.0
            for qa in q_amounts:
                for da in (d.amounts or []):
                    if da.get("currency") == qa.currency and abs(float(da.get("amount", -1)) - qa.amount) < 1e-3:
                        amount_boost += 3.0
                        matched_terms.append(qa.original)

            date_boost = 0.0
            for qd in q_dates:
                for dd in (d.dates or []):
                    if dd.get("iso") == qd.iso:
                        date_boost += 2.0

            # 4. Title & Heading Match Flags
            base_set = set(base_terms)
            title_tokens = set((fpos.get("title") or {}).keys())
            heading_tokens = set((fpos.get("section_heading") or {}).keys())
            title_match = bool(base_set and (base_set & title_tokens))
            heading_match = bool(base_set and (base_set & heading_tokens))

            # 5. Exact Keyword Match
            exact_kw_match = bool(base_terms) and all(t in doc_all_tokens for t in base_terms)

            # 6. Positional Phrase Match
            phrase_match = False
            if preferences.phrase_matching and analyzed_query.phrases:
                for ph in analyzed_query.phrases:
                    ph_toks = LexicalTokenizer.tokenize(ph, lowercase=True)
                    if not ph_toks:
                        continue
                    for fname in ("title", "section_heading", "body"):
                        if self._has_phrase_match(fpos.get(fname) or {}, ph_toks, preferences.phrase_slop):
                            phrase_match = True
                            break
                    if phrase_match:
                        break

            # 7. Proximity Match (word-order aware within configured span)
            proximity_match = False
            if preferences.proximity_matching and len(base_terms) >= 2:
                for fname in ("title", "section_heading", "body"):
                    if self._has_proximity_match(fpos.get(fname) or {}, base_terms, settings.PROXIMITY_MAX_SPAN):
                        proximity_match = True
                        break

            # Exact-match-only requirement filter
            if preferences.exact_match_required and not (exact_id_match or exact_kw_match or phrase_match):
                continue

            # Ignore totally zero-signal documents
            if (
                bm25_raw <= 0.0
                and not exact_id_match
                and not ocr_id_match
                and not phrase_match
                and amount_boost <= 0.0
                and date_boost <= 0.0
            ):
                continue

            # Separate composite ranking_score preserving raw bm25_raw untouched!
            ranking_score = bm25_raw
            if exact_id_match:
                ranking_score += settings.EXACT_IDENTIFIER_BOOST
            elif ocr_id_match:
                ranking_score += settings.EXACT_IDENTIFIER_BOOST * 0.65
            elif parent_clause_hit:
                ranking_score += settings.EXACT_IDENTIFIER_BOOST * 0.25
            if phrase_match:
                ranking_score += settings.PHRASE_MATCH_BOOST
            if proximity_match:
                ranking_score += settings.PROXIMITY_MATCH_BOOST
            if exact_kw_match:
                ranking_score += settings.EXACT_KEYWORD_BOOST
            ranking_score += amount_boost + date_boost

            if preferences.minimum_bm25_score is not None and bm25_raw < preferences.minimum_bm25_score and not exact_id_match:
                continue

            scored.append(
                {
                    "record": d,
                    "bm25_raw": round(bm25_raw, 6),
                    "ranking_score": round(ranking_score, 6),
                    "matched_terms": list(dict.fromkeys(matched_terms)),
                    "identifier_matches": list(dict.fromkeys(id_matches)),
                    "exact_keyword_match": exact_kw_match,
                    "exact_identifier_match": exact_id_match,
                    "phrase_match": phrase_match,
                    "proximity_match": proximity_match,
                    "title_match": title_match,
                    "heading_match": heading_match,
                    "fuzzy_match_used": fuzzy_used,
                    "boolean_satisfied": bool_ok,
                    "matched_field_boosts": matched_field_boosts,
                }
            )

        # Deterministic sorting & tie-breaking
        scored.sort(
            key=lambda x: (
                -x["ranking_score"],
                -int(x["exact_identifier_match"]),
                -x["bm25_raw"],
                str(x["record"].chunk_id),
            )
        )
        limited = scored[: max(1, top_k)]
        for rank_idx, item in enumerate(limited, start=1):
            item["lexical_rank"] = rank_idx
        return limited


def create_search_backend(backend_override: Optional[str] = None) -> Any:
    chosen = (backend_override or settings.SPARSE_BACKEND or "local_bm25").strip().lower()
    if chosen in {"elasticsearch", "opensearch"}:
        return ElasticsearchOpenSearchClient()
    return LocalBM25SearchEngine()
