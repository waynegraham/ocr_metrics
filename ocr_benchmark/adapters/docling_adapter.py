# Placeholder for Granite-Docling style adapter
from pathlib import Path
from .base import OCREngineAdapter
from ..utils import timeit, memory_usage_mb, gpu_snapshot

class DoclingAdapter(OCREngineAdapter):
    name = "docling"

    def __init__(self, device="cpu"):
        super().__init__(device=device)
        # Integrate when library is installed

    def run_page(self, image_path: Path, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        # Placeholder: no-op
        txt = ""
        text_path = out_dir / (image_path.stem + ".txt")
        text_path.write_text(txt, encoding="utf-8")
        stats = dict(time_sec=0.0, cpu_mem_mb=0.0, gpu_mem_mb=0.0)
        return dict(text_path=text_path, stats=stats)
