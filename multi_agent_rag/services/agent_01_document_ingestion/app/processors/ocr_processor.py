"""OCR processor using PaddleOCR with pytesseract and mock fallbacks."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from PIL import Image

from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.utils.image_utils import (
    preprocess_image_for_ocr,
)
from multi_agent_rag.shared.schemas.manifest import BoundingBox


@dataclass
class OCRLineResult:
    text: str
    confidence: float
    bounding_box: BoundingBox | None = None


class OCRProcessor:
    """Multi-engine OCR processor with PaddleOCR and Tesseract backends."""

    def __init__(self):
        self._paddle_ocr = None
        self._engine_name = "none"

        # Attempt to load PaddleOCR
        if settings.OCR_ENGINE.lower() == "paddleocr":
            try:
                from paddleocr import PaddleOCR
                self._paddle_ocr = PaddleOCR(use_angle_cls=True, lang=settings.OCR_LANGUAGES)
                self._engine_name = "paddleocr"
                logger.info("PaddleOCR engine initialized successfully")
            except Exception as e:
                logger.warning("PaddleOCR initialization failed: %s. Will fallback to Tesseract or basic OCR.", e)

        if not self._paddle_ocr:
            try:
                import pytesseract
                self._engine_name = "pytesseract"
                logger.info("pytesseract engine initialized as OCR fallback")
            except Exception:
                self._engine_name = "fallback"
                logger.warning("No system OCR engine available. Text recognition on images will be minimal.")

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def process_image(self, image_input: Image.Image | Path | str) -> list[OCRLineResult]:
        """Runs OCR on image and extracts text lines with confidence and bboxes."""
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input)
        else:
            img = image_input

        # Preprocess image
        enhanced = preprocess_image_for_ocr(img)
        w, h = enhanced.size

        results: list[OCRLineResult] = []

        if self._engine_name == "paddleocr" and self._paddle_ocr:
            try:
                import numpy as np
                img_np = np.array(enhanced)
                ocr_out = self._paddle_ocr.ocr(img_np, cls=True)

                if ocr_out and ocr_out[0]:
                    for line in ocr_out[0]:
                        box_coords = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                        text_tuple = line[1]  # (text, conf)
                        text, conf = text_tuple[0], float(text_tuple[1])

                        if conf >= settings.OCR_CONFIDENCE_THRESHOLD:
                            xs = [pt[0] for pt in box_coords]
                            ys = [pt[1] for pt in box_coords]
                            bbox = BoundingBox(
                                x0=max(0.0, min(xs) / w),
                                y0=max(0.0, min(ys) / h),
                                x1=min(1.0, max(xs) / w),
                                y1=min(1.0, max(ys) / h),
                            )
                            results.append(OCRLineResult(text=text, confidence=conf, bounding_box=bbox))
                return results
            except Exception as e:
                logger.warning("PaddleOCR inference error: %s. Falling back to tesseract.", e)

        if self._engine_name in ("pytesseract", "paddleocr"):
            try:
                import pytesseract
                data = pytesseract.image_to_data(enhanced, output_type=pytesseract.Output.DICT)
                n_boxes = len(data["text"])
                for i in range(n_boxes):
                    text = data["text"][i].strip()
                    conf = float(data["conf"][i]) / 100.0
                    if text and conf >= settings.OCR_CONFIDENCE_THRESHOLD:
                        x, y, bw, bh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                        bbox = BoundingBox(
                            x0=x / w,
                            y0=y / h,
                            x1=(x + bw) / w,
                            y1=(y + bh) / h,
                        )
                        results.append(OCRLineResult(text=text, confidence=conf, bounding_box=bbox))
                return results
            except Exception as ex:
                logger.debug("Tesseract OCR failed: %s", ex)

        return results

