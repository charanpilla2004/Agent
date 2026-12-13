"""Module 6.5: Keyword & Acronym Extractor reusing Agent 02 RAKE + TF-IDF + Terminology Map."""
import re
from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer

from agents.agent_07_query_transformation_decomposition.app.core.config import (
    DEFAULT_TERMINOLOGY_MAP,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    KeywordExtractionResult,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.keyword_extractor import (
    KeywordExtractor as Agent02KeywordExtractor,
)


class QueryKeywordExtractor:
    """Extracts exact keywords separately from semantic expansions using RAKE + TF-IDF."""

    @staticmethod
    def extract(query: str, max_keywords: int = 12) -> KeywordExtractionResult:
        if not query or not query.strip():
            return KeywordExtractionResult()

        # 1. Exact keyphrases via Agent 02 RAKE extractor
        rake_phrases = Agent02KeywordExtractor.extract_keywords(query, max_keywords=max_keywords)

        # 2. Exact single tokens & TF-IDF scoring
        scores: Dict[str, float] = {}
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            mat = vec.fit_transform([query])
            names = vec.get_feature_names_out()
            weights = mat.toarray()[0]
            for name, w in sorted(zip(names, weights), key=lambda x: x[1], reverse=True)[:max_keywords]:
                scores[str(name)] = round(float(w), 4)
        except Exception:
            pass

        acronyms = list(dict.fromkeys(re.findall(r"\b[A-Z]{2,6}\b", query)))
        exact_keywords = list(dict.fromkeys(rake_phrases + [k for k in scores.keys() if len(k) > 2]))[:max_keywords]

        # 3. Domain terminology & semantic expansions (kept strictly separate from exact keywords)
        q_low = query.lower()
        domain_terms: List[str] = []
        semantic_keywords: List[str] = []
        for term, expansions in DEFAULT_TERMINOLOGY_MAP.items():
            if re.search(rf"\b{re.escape(term)}\b", q_low):
                domain_terms.append(term)
                semantic_keywords.extend(expansions[:2])

        semantic_keywords = [
            s for s in dict.fromkeys(semantic_keywords) if s.lower() not in {k.lower() for k in exact_keywords}
        ]

        return KeywordExtractionResult(
            exact_keywords=exact_keywords,
            semantic_keywords=semantic_keywords[:max_keywords],
            domain_terms=list(dict.fromkeys(domain_terms)),
            acronyms=acronyms,
            keyword_scores=scores,
        )
