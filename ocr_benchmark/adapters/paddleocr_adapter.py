# Requires: pip install paddleocr and (optional) paddlepaddle-gpu
from pathlib import Path
from .base import OCREngineAdapter
from ..utils import timeit, memory_usage_mb, gpu_snapshot
import json

class PaddleOCRAdapter(OCREngineAdapter):
    name = "paddleocr"
    supports_boxes = True

    def __init__(self, device="cpu"):
        super().__init__(device=device)
        from paddleocr import PaddleOCR
        use_gpu = self.device != "cpu"
        self.ocr = PaddleOCR(use_angle_cls=True, lang='arabic', use_gpu=use_gpu)

    def run_page(self, image_path: Path, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        done = timeit()
        cpu0 = memory_usage_mb()
        gpu0 = gpu_snapshot()
        result = self.ocr.ocr(str(image_path), cls=True)
        lines = []
        texts = []
        for res in result:
            for line in res:
                box = line[0]  # 4-point polygon
                txt = line[1][0]
                xs = [p[0] for p in box]; ys = [p[1] for p in box]
                bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
                lines.append((bbox, txt))
                texts.append(txt)
        text_path = out_dir / (image_path.stem + ".txt")
        text_path.write_text("\n".join(texts), encoding="utf-8")
        boxes_json = out_dir / (image_path.stem + ".boxes.json")
        boxes_json.write_text(json.dumps([{"box":b, "text":t} for b,t in lines], ensure_ascii=False), encoding="utf-8")
        stats = dict(time_sec=done(), cpu_mem_mb=memory_usage_mb()-cpu0, gpu_mem_mb=max(0, gpu_snapshot()-gpu0))
        return dict(text_path=text_path, boxes_json=boxes_json, stats=stats)
