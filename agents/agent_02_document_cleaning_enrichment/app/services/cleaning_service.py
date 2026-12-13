"""Text cleaning and normalization pipeline service."""
from typing import Optional
from agents.agent_02_document_cleaning_enrichment.app.core.duplicate_detector import DuplicateDetector
from agents.agent_02_document_cleaning_enrichment.app.core.header_footer_detector import HeaderFooterDetector
from agents.agent_02_document_cleaning_enrichment.app.core.html_cleaner import HtmlCleaner
from agents.agent_02_document_cleaning_enrichment.app.core.ocr_noise_cleaner import OcrNoiseCleaner
from agents.agent_02_document_cleaning_enrichment.app.core.text_normalizer import TextNormalizer
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import CleanedPage


class CleaningService:
    """Orchestrates comprehensive multi-pass document cleaning and structural normalization."""

    @classmethod
    def clean_text_block(cls, text: str) -> str:
        """Executes full normalization, noise cleaning, HTML stripping, and deduplication on a text block."""
        if not text:
            return ""

        # 1. HTML stripping & unescaping
        text = HtmlCleaner.clean_html(text)

        # 2. Text normalization (Unicode NFC, ligatures, bullets, whitespace)
        text = TextNormalizer.normalize(text)

        # 3. OCR noise removal, broken hyphenation repair, divider cleanup
        text = OcrNoiseCleaner.clean_noise(text)

        # 4. Remove consecutive duplicate lines
        text = DuplicateDetector.deduplicate_consecutive_lines(text)

        return text.strip()

    @classmethod
    def clean_document_pages(
        cls, pages: list[dict[str, str]]
    ) -> tuple[list[CleanedPage], set[str]]:
        """
        Processes a multi-page document through multi-pass cleaning and header/footer stripping.
        Args:
            pages: List of dicts with 'page_number' and 'text'.
        Returns:
            Tuple of (list_of_CleanedPage, detected_boilerplate_lines)
        """
        if not pages:
            return [], set()

        # Pass 1: Header, footer, and page number removal across pages
        cleaned_page_texts, boilerplate = HeaderFooterDetector.detect_and_clean_pages(pages)

        # Pass 2: Deep normalization on each page
        cleaned_pages: list[CleanedPage] = []
        for idx, text in enumerate(cleaned_page_texts):
            p_num = pages[idx].get("page_number", idx + 1)
            final_text = cls.clean_text_block(text)
            cleaned_pages.append(
                CleanedPage(
                    page_number=p_num,
                    text=final_text,
                    char_count=len(final_text),
                    word_count=len(final_text.split()),
                )
            )

        return cleaned_pages, boilerplate

