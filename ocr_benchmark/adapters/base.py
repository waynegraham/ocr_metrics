from pathlib import Path
from typing import Dict, Any

class OCREngineAdapter:
    name = "base"
    supports_alto = False
    supports_hocr = False
    supports_pagexml = False
    supports_boxes = False

    def __init__(self, device: str = "cpu"):
        self.device = device

    def run_page(self, image_path: Path, out_dir: Path) -> Dict[str, Any]:
        """Run OCR on one image. Return dict with keys:
        - text_path
        - alto_path (optional)
        - hocr_path (optional)
        - pagexml_path (optional)
        - boxes_json (optional)  # list of line boxes and text
        - stats: {time_sec, cpu_mem_mb, gpu_mem_mb}
        """
        raise NotImplementedError
