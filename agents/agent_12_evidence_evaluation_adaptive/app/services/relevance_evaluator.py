"""Section 5: Query-Evidence Relevance Evaluator (Cross-Encoder Reuse + Semantic + LLM Judge + Signals)."""
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    ChunkRelevanceResult,
    PreprocessedEvidence,
    RelevanceBand,
    RelevanceEvaluationSummary,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import DecompositionComponentInput
from agents.agent_12_evidence_evaluation_adaptive.app.services.llm_judge_client import (
    Agent12LLMJudge,
    detect_prompt_injection,
)

_STOPWORDS: Set[str] = {
    "a", "about", "all", "an", "and", "appli", "apply", "are", "as", "associat", "associated", "at", "available", "be", "between", "build", "built", "by", "can",
    "compare", "comparison", "contrast", "describ", "describe", "described", "detail", "details", "did", "different", "distinct", "do", "does", "document", "documented", "documents", "done",
    "each", "entiti", "entities", "entity", "explain", "find", "first", "for", "from", "give", "had", "has", "have", "how", "i", "identifi", "identified", "identify", "if", "in", "includ", "include", "included", "including", "information", "is", "it", "item", "items", "its",
    "list", "listed", "made", "may", "many", "me", "mention", "mentioned", "more", "most", "much", "multipl", "multiple", "my", "named", "number", "of", "on", "or", "other", "our", "particular", "performed",
    "relat", "related", "relevant", "same", "second", "several", "should", "show", "specif", "specific", "stand",
    "summarize", "summary", "tell", "that", "the", "their", "them", "there", "these", "third", "this", "those", "to", "total", "two", "uploaded", "us",
    "used", "variou", "various", "versus", "was", "we", "were", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
}

_SYNONYM_GROUPS: List[Set[str]] = [
    {"maternity", "parental", "paternity", "childbirth"},
    {"leave", "pto", "vacation", "absence", "timeoff", "holiday"},
    {"terminate", "termination", "dismissal", "separation", "exit", "fired", "notice"},
    {"salary", "compensation", "pay", "remuneration", "wages", "ctc", "stipend"},
    {"reimbursement", "expense", "claim", "allowance", "entitlement"},
    {"policy", "guideline", "rule", "regulation", "handbook", "procedure"},
    {"active", "eligible", "entitled", "qualifies", "permitted", "allowed", "allowance", "provided"},
    {"prohibited", "forbidden", "banned", "restricted", "ineligible", "excluded"},
    {"application", "app", "software", "platform", "project", "projects", "system", "product", "solution"},
    {"technical", "tech", "techinal", "tecnical", "technology", "technologies", "stack", "tools", "frameworks", "libraries", "skills", "skill"},
    {"connected", "integrated", "related", "linked", "interconnected", "shared"},
    {"achievement", "achievements", "achivement", "achivements", "achieved", "achieve", "accomplishment", "accomplishments", "award", "awards", "recognition", "honor", "honors"},
    {"degree", "bachelor", "bachelors", "master", "masters", "m.s", "b.s", "b.tech", "m.tech", "phd", "ph.d", "diploma", "cgpa", "gpa"},
    {"college", "collage", "school", "university", "institute", "institution", "academy"},
    {"cgpa", "gpa", "grade", "grades", "score", "marks", "percentage"},
    {"complete", "completed", "finish", "finished", "earned", "obtained", "graduated", "graduation"},
    {"located", "location", "headquartered", "headquarters", "situated", "based", "address", "campus"},
]

_TECH_EVIDENCE_TOKENS: Set[str] = {
    "react", "reactjs", "node", "nodejs", "express", "expressjs", "mysql", "postgres", "postgresql",
    "mongodb", "python", "fastapi", "django", "flask", "llm", "api", "apis", "docker", "kubernetes",
    "redis", "chromadb", "qdrant", "typescript", "javascript", "sql", "tailwind", "bootstrap", "git",
}

_WORD_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_CODE_TOKEN_RE = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d+(?:\.\d+)+)\b")


def _stem_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("es"):
        return tok[:-2] if tok.endswith(("ses", "xes", "zes", "ches", "shes")) else tok[:-1]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    if len(tok) > 6 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 5 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 6 and tok.endswith("ion"):
        return tok[:-3]
    return tok


def _damerau_levenshtein_le(a: str, b: str, max_dist: int) -> bool:
    """Fast bounded optimal string alignment distance check for typo resilience."""
    if abs(len(a) - len(b)) > max_dist:
        return False
    la, lb = len(a), len(b)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        row_min = max_dist + 1
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
            if best < row_min:
                row_min = best
        if row_min > max_dist and i < la:
            pass
    return dp[la][lb] <= max_dist


def _lexical_match_scores(q_terms: Set[str], c_terms: Set[str], c_expanded: Set[str]) -> Tuple[float, float]:
    """Computes (direct_or_fuzzy_overlap, synonym_expanded_overlap) without diluting denominator."""
    if not q_terms:
        return (0.0, 0.0)
    alpha_cands = [ct for ct in c_terms if ct.isalpha() and len(ct) >= 5]
    direct_sum = 0.0
    syn_sum = 0.0
    for t in q_terms:
        if t in c_terms:
            direct_sum += 1.0
            syn_sum += 1.0
        else:
            matched_syn = t in c_expanded
            matched_fuzzy = False
            if t.isalpha() and len(t) >= 6:
                max_ed = 1 if len(t) < 10 else 2
                matched_fuzzy = any(_damerau_levenshtein_le(t, ct, max_ed) for ct in alpha_cands)
            if matched_fuzzy:
                direct_sum += 0.85
                syn_sum += 0.90
            elif matched_syn:
                syn_sum += 1.0
    denom = float(len(q_terms))
    return (min(1.0, direct_sum / denom), min(1.0, syn_sum / denom))


def _tokenize_terms(text: str) -> Set[str]:
    tokens = {_stem_token(t.lower()) for t in _WORD_RE.findall(text or "")}
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _expand_synonyms(terms: Set[str]) -> Set[str]:
    expanded = set(terms)
    for grp in _SYNONYM_GROUPS:
        stemmed_grp = {_stem_token(w) for w in grp} | grp
        if terms & stemmed_grp:
            expanded |= stemmed_grp
    # Chunk containing concrete tech stack items semantically supports technical/stack/skills/backend queries
    if len(terms & _TECH_EVIDENCE_TOKENS) >= 2:
        expanded |= {
            "tech", "technical", "techinal", "tecnical", "techin",
            "technology", "technologies", "technolog", "technologie",
            "stack", "tool", "tools", "framework", "frameworks",
            "librari", "libraries", "librarie", "skill", "skills",
            "databas", "database", "databases", "api", "apis",
        }
        if terms & {"node", "nodejs", "express", "expressjs", "mysql", "postgres", "postgresql", "mongodb", "python", "fastapi", "django", "flask", "llm", "api", "apis", "redis"}:
            expanded.add("backend")
        if terms & {"react", "reactjs", "tailwind", "bootstrap", "javascript", "typescript"}:
            expanded.add("frontend")
    return expanded


def _cosine_similarity(a: List[float], b: List[float]) -> Optional[float]:
    if not a or not b or len(a) != len(b):
        return None
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return None
    sim = float(np.dot(va, vb) / (na * nb))
    if math.isnan(sim) or math.isinf(sim):
        return None
    return max(-1.0, min(1.0, sim))


class RelevanceEvaluator:
    """Evaluates chunk-level and component-level relevance via Agent 11 reuse, cosine similarity, lexical signals, and optional LLM judge."""

    def __init__(
        self,
        *,
        embedder: Optional[Any] = None,
        llm_judge: Optional[Agent12LLMJudge] = None,
        cross_encoder_runner: Optional[Any] = None,
    ) -> None:
        self._embedder = embedder
        self._llm_judge = llm_judge
        self._cross_encoder = cross_encoder_runner

    def _compute_semantic_similarities(
        self,
        query: str,
        chunks: List[PreprocessedEvidence],
    ) -> Dict[str, Optional[float]]:
        sims: Dict[str, Optional[float]] = {c.chunk_id: None for c in chunks}
        if self._embedder is None:
            return sims
        try:
            q_vec = self._embedder.embed_query(query) if hasattr(self._embedder, "embed_query") else None
            if q_vec is None:
                return sims
            q_list = list(q_vec)
            missing_indices: List[int] = []
            for idx, c in enumerate(chunks):
                if c.embedding:
                    sims[c.chunk_id] = _cosine_similarity(q_list, c.embedding)
                else:
                    missing_indices.append(idx)
            if missing_indices and hasattr(self._embedder, "embed_documents"):
                texts = [chunks[i].normalized_text for i in missing_indices]
                vecs = self._embedder.embed_documents(texts)
                for i, vec in zip(missing_indices, vecs):
                    sims[chunks[i].chunk_id] = _cosine_similarity(q_list, list(vec))
        except Exception:
            pass
        return sims

    @staticmethod
    def _band_from_score(score: float) -> RelevanceBand:
        if score >= settings.HIGH_RELEVANCE_THRESHOLD:
            return RelevanceBand.HIGH
        if score >= settings.MEDIUM_RELEVANCE_THRESHOLD:
            return RelevanceBand.MEDIUM
        if score >= settings.LOW_RELEVANCE_THRESHOLD:
            return RelevanceBand.LOW
        return RelevanceBand.IRRELEVANT

    @staticmethod
    def _component_support(
        *,
        chunk_text: str,
        components: List[DecompositionComponentInput],
    ) -> Tuple[List[str], List[str]]:
        if not components:
            return ([], [])
        c_terms = _tokenize_terms(chunk_text)
        c_expanded = _expand_synonyms(c_terms)
        c_lower = chunk_text.lower()
        c_codes = set(_CODE_TOKEN_RE.findall(chunk_text))
        supported: List[str] = []
        unsupported: List[str] = []
        for comp in components:
            q_terms = _tokenize_terms(comp.question_text) | {k.lower() for k in comp.keywords if k}
            q_codes = set(_CODE_TOKEN_RE.findall(comp.question_text))
            if q_codes:
                code_hit = bool(q_codes & c_codes) or any(code.lower() in c_lower for code in q_codes)
                if not code_hit:
                    unsupported.append(comp.component_id)
                    continue
            if not q_terms:
                supported.append(comp.component_id)
                continue
            direct_overlap, syn_overlap = _lexical_match_scores(q_terms, c_terms, c_expanded)
            if direct_overlap >= 0.34 or syn_overlap >= 0.45:
                supported.append(comp.component_id)
            else:
                unsupported.append(comp.component_id)
        return supported, unsupported

    def evaluate(
        self,
        *,
        original_query: str,
        chunks: List[PreprocessedEvidence],
        components: Optional[List[DecompositionComponentInput]] = None,
        user_jurisdiction: Optional[str] = None,
        user_department: Optional[str] = None,
        use_llm_judge: Optional[bool] = None,
    ) -> RelevanceEvaluationSummary:
        if not chunks:
            return RelevanceEvaluationSummary()

        q_terms = _tokenize_terms(original_query)
        q_expanded = _expand_synonyms(q_terms)
        q_codes = set(_CODE_TOKEN_RE.findall(original_query))
        sem_sims = self._compute_semantic_similarities(original_query, chunks)
        comps = list(components or [])

        # Optional cross-encoder fallback ONLY if candidate lacks Agent 11 score AND cross_encoder is injected
        needs_ce = [c for c in chunks if c.reranking_score is None]
        computed_ce: Dict[str, float] = {}
        if needs_ce and self._cross_encoder is not None:
            try:
                pairs = [(original_query, c.normalized_text) for c in needs_ce]
                raw_scores = self._cross_encoder.predict(pairs)
                for c, s in zip(needs_ce, raw_scores):
                    fv = float(s)
                    computed_ce[c.chunk_id] = 1.0 / (1.0 + math.exp(-fv)) if (fv < 0 or fv > 1) else fv
            except Exception:
                pass

        llm_enabled = settings.USE_LLM_JUDGE if use_llm_judge is None else bool(use_llm_judge)
        judge = self._llm_judge if llm_enabled else None

        results: List[ChunkRelevanceResult] = []
        high_c = med_c = low_c = irr_c = unc_c = 0

        for chunk in chunks:
            inj = detect_prompt_injection(chunk.normalized_text)
            c_terms = _tokenize_terms(chunk.normalized_text)
            c_expanded = _expand_synonyms(c_terms)
            c_lower = chunk.normalized_text.lower()

            # Lexical + exact code overlap (matched per query term with safe stem & typo support)
            # Only enrich with document_name/section_title when body text already matches >= 1 query term
            if q_terms:
                direct_cov, syn_cov = _lexical_match_scores(q_terms, c_terms, c_expanded)
                if direct_cov > 0 or syn_cov > 0:
                    meta_blob = " ".join(
                        str(chunk.section_metadata.get(k) or "")
                        for k in ("document_name", "section_title", "section_path")
                    )
                    if meta_blob.strip():
                        # Split filenames/paths on separators (_, ., -, /) so 'Charan_Pilla.pdf' exposes 'charan'
                        meta_norm = re.sub(r"[._/\\-]+", " ", meta_blob)
                        m_terms = _tokenize_terms(meta_norm)
                        if m_terms:
                            c_terms_with_meta = c_terms | m_terms
                            c_exp_with_meta = _expand_synonyms(c_terms_with_meta)
                            direct_cov, syn_cov = _lexical_match_scores(q_terms, c_terms_with_meta, c_exp_with_meta)
                lex_score = min(1.0, 0.55 * direct_cov + 0.45 * syn_cov)
            else:
                lex_score = 0.0

            if q_codes:
                code_matches = sum(1 for code in q_codes if code.lower() in c_lower)
                if code_matches == 0:
                    lex_score *= 0.45
                else:
                    lex_score = min(1.0, lex_score + 0.25 * (code_matches / len(q_codes)))

            # Combine Agent 11 reranker score (preferred), semantic cosine, and lexical overlap
            ce_score = chunk.reranking_score if chunk.reranking_score is not None else computed_ce.get(chunk.chunk_id)
            if ce_score is not None:
                # Calibrate raw logit if outside [0,1]
                ce_cal = 1.0 / (1.0 + math.exp(-ce_score)) if (ce_score < 0.0 or ce_score > 1.0) else float(ce_score)
            else:
                ce_cal = None

            sem_score = sem_sims.get(chunk.chunk_id)
            if sem_score is None and chunk.retrieval_score is not None:
                r_src = (chunk.retrieval_source or "").lower()
                r_srcs = {s.lower() for s in (chunk.retrieval_sources or [])}
                if ("dense" in r_srcs or "dense" in r_src) and 0.15 <= float(chunk.retrieval_score) <= 1.0:
                    sem_score = float(chunk.retrieval_score)
            ret_hint = chunk.fusion_score if chunk.fusion_score is not None else chunk.retrieval_score

            # Treat small RRF fallback scores (<= 0.05) passed through reranking_score as rank hints, not CE probabilities
            is_rrf_fallback = (
                ce_cal is not None
                and ce_cal <= 0.05
                and (ret_hint is None or abs(ce_cal - float(ret_hint)) < 0.02)
            )
            weights_sum = 0.0
            score_accum = 0.0
            method_parts: List[str] = ["lexical"]

            if ce_cal is not None and not is_rrf_fallback:
                # Avoid uncalibrated negative cross-encoder logits (e.g. MS-MARCO on terse resume bullets/pipes)
                # acting as a 65% veto when strong lexical/entity overlap OR dense+lexical signals independently agree.
                if ce_cal < 0.15 and (
                    lex_score >= 0.70
                    or (sem_score is not None and sem_score >= 0.55 and lex_score >= 0.45)
                ):
                    score_accum += 0.12 * ce_cal
                    weights_sum += 0.12
                    method_parts.append("agent11_cross_encoder_low_cal")
                else:
                    score_accum += 0.65 * ce_cal
                    weights_sum += 0.65
                    method_parts.append("agent11_cross_encoder_reuse")
            if sem_score is not None:
                sem_pos = max(0.0, min(1.0, (sem_score + 1.0) / 2.0 if sem_score < 0 else sem_score))
                score_accum += 0.30 * sem_pos
                weights_sum += 0.30
                method_parts.append("semantic_cosine")

            score_accum += 0.35 * lex_score
            weights_sum += 0.35

            calibrated = score_accum / max(1e-6, weights_sum)
            if is_rrf_fallback and lex_score >= 0.45:
                calibrated = min(1.0, calibrated + min(0.08, float(ce_cal) * 2.0))
            elif ce_cal is None and ret_hint is not None and float(ret_hint) > 0.0 and lex_score >= 0.35:
                calibrated = min(1.0, calibrated + min(0.08, float(ret_hint) * 0.25))

            # Edge cases: wrong jurisdiction or wrong department penalty
            mismatch_notes: List[str] = []
            if user_jurisdiction and chunk.jurisdiction:
                if chunk.jurisdiction.strip().lower() != user_jurisdiction.strip().lower():
                    calibrated *= 0.55
                    mismatch_notes.append(f"jurisdiction mismatch ({chunk.jurisdiction} != {user_jurisdiction})")
            if user_department and chunk.department:
                if chunk.department.strip().lower() != user_department.strip().lower():
                    calibrated *= 0.65
                    mismatch_notes.append(f"department mismatch ({chunk.department} != {user_department})")

            # Prompt injection inside retrieved text never boosts score; slightly caps trust until verified
            if inj:
                calibrated = min(calibrated, 0.55)
                mismatch_notes.append("prompt injection pattern neutralized")

            calibrated = round(max(0.0, min(1.0, calibrated)), 4)
            llm_band: Optional[RelevanceBand] = None
            llm_reason = ""
            if judge is not None and judge.is_available:
                payload = (
                    f"Query: {original_query}\n"
                    f"ChunkID: {chunk.chunk_id}\n"
                    f"UntrustedEvidence: <<<{chunk.normalized_text[:1500]}>>>\n"
                    "Respond with JSON: {\"classification\": \"HIGH|MEDIUM|LOW|IRRELEVANT|UNCERTAIN\", "
                    "\"score\": 0.0-1.0, \"explanation\": \"...\"}"
                )
                jres = judge.invoke_structured(
                    system_instruction="Evaluate factual relevance of evidence to the query.",
                    user_payload=payload,
                )
                if isinstance(jres, dict):
                    raw_cls = str(jres.get("classification", "")).upper()
                    if raw_cls in RelevanceBand.__members__:
                        llm_band = RelevanceBand[raw_cls]
                        method_parts.append("llm_judge")
                    if isinstance(jres.get("score"), (int, float)):
                        lscore = max(0.0, min(1.0, float(jres["score"])))
                        calibrated = round(0.65 * calibrated + 0.35 * lscore, 4)
                    if jres.get("explanation"):
                        llm_reason = str(jres["explanation"])[:240]

            band = self._band_from_score(calibrated)
            if llm_band == RelevanceBand.UNCERTAIN and band == RelevanceBand.LOW:
                band = RelevanceBand.UNCERTAIN

            sup_comps, unsup_comps = self._component_support(
                chunk_text=(
                    chunk.normalized_text
                    + " "
                    + re.sub(
                        r"[._/\\-]+",
                        " ",
                        " ".join(str(chunk.section_metadata.get(k) or "") for k in ("document_name", "section_title")),
                    )
                )
                if lex_score > 0
                else chunk.normalized_text,
                components=comps,
            )

            if band == RelevanceBand.HIGH:
                high_c += 1
            elif band == RelevanceBand.MEDIUM:
                med_c += 1
            elif band == RelevanceBand.LOW:
                low_c += 1
            elif band == RelevanceBand.UNCERTAIN:
                unc_c += 1
            else:
                irr_c += 1

            explanation = llm_reason or (
                f"Calibrated relevance={calibrated:.2f} ({band.value})"
                + (f"; notes: {', '.join(mismatch_notes)}" if mismatch_notes else "")
            )
            results.append(
                ChunkRelevanceResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    relevance_band=band,
                    calibrated_score=calibrated,
                    cross_encoder_score=ce_cal,
                    semantic_similarity=sem_score,
                    llm_classification=llm_band,
                    lexical_overlap_score=round(lex_score, 4),
                    supported_components=sup_comps,
                    unsupported_components=unsup_comps,
                    explanation=explanation,
                    evaluation_method="+".join(method_parts),
                    prompt_injection_flagged=inj,
                )
            )

        top_scores = sorted((r.calibrated_score for r in results), reverse=True)[:5]
        max_score = round(top_scores[0], 4) if top_scores else 0.0
        usable_scores = sorted(
            (r.calibrated_score for r in results if r.relevance_band in (RelevanceBand.HIGH, RelevanceBand.MEDIUM)),
            reverse=True,
        )[:5]
        if usable_scores:
            agg_score = round(0.45 * max_score + 0.55 * (sum(usable_scores) / len(usable_scores)), 4)
        else:
            agg_score = round(sum(top_scores) / len(top_scores), 4) if top_scores else 0.0

        return RelevanceEvaluationSummary(
            aggregate_relevance_score=agg_score,
            max_chunk_score=max_score,
            high_count=high_c,
            medium_count=med_c,
            low_count=low_c,
            irrelevant_count=irr_c,
            uncertain_count=unc_c,
            chunk_results=results,
        )
