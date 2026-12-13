"""Image processing utilities for OCR enhancement and thumbnail generation."""
import io
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter


def create_thumbnail(image_path: str | Path, output_path: str | Path, max_size: tuple[int, int] = (300, 300)) -> str:
    """Generates an optimized thumbnail for a document page or image."""
    with Image.open(image_path) as img:
        img.thumbnail(max_size)
        img.convert("RGB").save(output_path, "JPEG", quality=85)
    return str(output_path)


def preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Enhances image contrast and binarizes for superior OCR accuracy."""
    # Convert to grayscale
    gray = image.convert("L")
    # Increase contrast
    enhancer = ImageEnhance.Contrast(gray)
    enhanced = enhancer.enhance(2.0)
    # Slight sharpen filter
    sharpened = enhanced.filter(ImageFilter.SHARPEN)
    return sharpened


def pil_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
    """Converts a PIL Image object into bytes buffer."""
    buf = io.BytesIO()
    image.save(buf, format=format)
    return buf.getvalue()

