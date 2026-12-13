"""Unified Query Analysis Pipeline bundling Normalization, Identifiers, Entities, Synonyms & Boolean AST."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.agent_09_sparse_retrieval.app.nlp.boolean_parser import BooleanNode, SafeBooleanQueryParser
from agents.agent_09_sparse_retrieval.app.nlp.entity_extractor import ExtractedEntitiesBundle, EntityExtractor
from agents.agent_09_sparse_retrieval.app.nlp.identifier_extractor import ExtractedIdentifier, IdentifierExtractor
from agents.agent_09_sparse_retrieval.app.nlp.normalizer import NormalizedQueryResult, QueryNormalizer
from agents.agent_09_sparse_retrieval.app.nlp.terminology import TerminologyExpansionResult, TerminologyManager
from agents.agent_09_sparse_retrieval.app.nlp.tokenizer import LexicalTokenizer


@dataclass
class AnalyzedSparseQuery:
    original_query: str
    normalized: NormalizedQueryResult
    identifiers: List[ExtractedIdentifier] = field(default_factory=list)
    entities: ExtractedEntitiesBundle = field(default_factory=ExtractedEntitiesBundle)
    phrases: List[str] = field(default_factory=list)
    word_ngrams: List[str] = field(default_factory=list)
    boolean_ast: Optional[BooleanNode] = None
    has_boolean_ops: bool = False
    terminology: Optional[TerminologyExpansionResult] = None

    @property
    def search_terms(self) -> List[str]:
        terms = list(dict.fromkeys(self.normalized.filtered_tokens))
        return terms or list(dict.fromkeys(self.normalized.tokens))

    @property
    def identifier_values(self) -> List[str]:
        vals: List[str] = []
        for ident in self.identifiers:
            vals.append(ident.normalized)
            if ident.original != ident.normalized:
                vals.append(ident.original)
        return list(dict.fromkeys(vals))


class SparseQueryAnalyzer:
    """Runs complete lexical analysis without touching upstream Agent 7 query rewriting."""

    def __init__(self, terminology_manager: Optional[TerminologyManager] = None):
        self.terminology_manager = terminology_manager or TerminologyManager()

    def analyze(
        self,
        query: str,
        *,
        tenant_id: Optional[str] = None,
        kb_ids: Optional[List[str]] = None,
        domain: Optional[str] = None,
        language: str = "en",
        enable_synonyms: bool = True,
        enable_boolean: bool = True,
        verified_aliases: Optional[Dict[str, str]] = None,
    ) -> AnalyzedSparseQuery:
        norm = QueryNormalizer.normalize(query, language=language)
        identifiers = IdentifierExtractor.extract(norm.normalized_query)
        entities = EntityExtractor.extract_all(norm.normalized_query, verified_aliases=verified_aliases)

        ast = None
        phrases: List[str] = []
        has_bool = False
        if enable_boolean:
            ast, phrases, has_bool = SafeBooleanQueryParser.parse(norm.normalized_query)

        # If unquoted query is 2-5 content words (non-boolean), treat sequence as candidate phrase/proximity target
        if not phrases and 2 <= len(norm.filtered_tokens) <= 5 and not has_bool:
            phrases = [" ".join(norm.filtered_tokens)]

        bigrams = LexicalTokenizer.word_ngrams(norm.filtered_tokens, n=2)

        protected = [i.normalized for i in identifiers] + [i.original for i in identifiers]
        term_exp = None
        if enable_synonyms:
            term_exp = self.terminology_manager.expand_terms(
                norm.filtered_tokens,
                tenant_id=tenant_id,
                kb_ids=kb_ids,
                domain=domain,
                protected_identifiers=protected,
            )

        return AnalyzedSparseQuery(
            original_query=norm.original_query,
            normalized=norm,
            identifiers=identifiers,
            entities=entities,
            phrases=phrases,
            word_ngrams=bigrams,
            boolean_ast=ast,
            has_boolean_ops=has_bool,
            terminology=term_exp,
        )
