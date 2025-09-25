# Requires: pip install kraken
from pathlib import Path
from .base import OCREngineAdapter
from ..utils import timeit, memory_usage_mb, gpu_snapshot
import json

class KrakenAdapter(OCREngineAdapter):
    name = "kraken"
    supports_pagexml = True

    def __init__(self, device="cpu", model_path:str=None):
        super().__init__(device=device)
        self.model_path = model_path  # e.g., path to Zenodo model

    def run_page(self, image_path: Path, out_dir: Path):
        # Minimal placeholder: call kraken segment + ocr via CLI for PAGE-XML (if installed)
        import subprocess, tempfile
        out_dir.mkdir(parents=True, exist_ok=True)
        done = timeit()
        cpu0 = memory_usage_mb()
        gpu0 = gpu_snapshot()
        pagexml_path = out_dir / (image_path.stem + ".page.xml")
        try:
            cmd = ["ketos", "seg", "-i", str(image_path), "-o", str(pagexml_path)]
            subprocess.run(cmd, check=True, capture_output=True)
            cmd = ["ocr", "-i", str(image_path), "-o", str(pagexml_path), "-m", self.model_path] if self.model_path else ["ocr", "-i", str(image_path), "-o", str(pagexml_path)]
            subprocess.run(cmd, check=True, capture_output=True)
        except Exception as e:
            pagexml_path.write_text(f"<error>{e}</error>", encoding="utf-8")
        stats = dict(time_sec=done(), cpu_mem_mb=memory_usage_mb()-cpu0, gpu_mem_mb=max(0, gpu_snapshot()-gpu0))
        return dict(pagexml_path=pagexml_path, stats=stats)
