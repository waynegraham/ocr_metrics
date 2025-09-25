import pytesseract, json, time
from pathlib import Path
from PIL import Image
from .base import OCREngineAdapter
from ..utils import timeit, memory_usage_mb, gpu_snapshot

class TesseractAdapter(OCREngineAdapter):
    name = "tesseract"
    supports_alto = True
    supports_hocr = True
    supports_boxes = False

    def run_page(self, image_path: Path, out_dir: Path):
        done = timeit()
        cpu0 = memory_usage_mb()
        gpu0 = gpu_snapshot()
        out_dir.mkdir(parents=True, exist_ok=True)
        img = Image.open(image_path)

        # Text
        txt = pytesseract.image_to_string(img, lang="ara")
        text_path = out_dir / (image_path.stem + ".txt")
        text_path.write_text(txt, encoding="utf-8")

        # hOCR
        hocr = pytesseract.image_to_pdf_or_hocr(img, extension='hocr', lang="ara")
        hocr_path = out_dir / (image_path.stem + ".hocr.html")
        hocr_path.write_bytes(hocr)

        # ALTO (tesseract >= 5)
        try:
            alto_xml = pytesseract.image_to_alto_xml(img, lang="ara")
            alto_path = out_dir / (image_path.stem + ".alto.xml")
            alto_path.write_text(alto_xml, encoding="utf-8")
        except Exception:
            alto_path = None

        stats = dict(time_sec=done(), cpu_mem_mb=memory_usage_mb()-cpu0, gpu_mem_mb=max(0, gpu_snapshot()-gpu0))
        return dict(text_path=text_path, hocr_path=hocr_path, alto_path=alto_path, stats=stats)
