import json, time
from pathlib import Path
from PIL import Image
from .base import OCREngineAdapter
from ..utils import timeit, memory_usage_mb, gpu_snapshot
import easyocr

class EasyOCRAdapter(OCREngineAdapter):
    name = "easyocr"
    supports_boxes = True

    def __init__(self, device="cpu"):
        super().__init__(device=device)
        gpu = self.device != "cpu"
        self.reader = easyocr.Reader(['ar'], gpu=gpu)

    def run_page(self, image_path: Path, out_dir: Path):
        done = timeit()
        cpu0 = memory_usage_mb()
        gpu0 = gpu_snapshot()
        out_dir.mkdir(parents=True, exist_ok=True)
        result = self.reader.readtext(str(image_path), detail=1, paragraph=False)
        # result: [ [box, text, conf], ... ], box: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        # Simplify to line boxes as bbox around each detection
        lines = []
        texts = []
        for item in result:
            poly, txt, conf = item
            xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
            box = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
            lines.append((box, txt))
            texts.append(txt)
        # Save text
        text_path = out_dir / (image_path.stem + ".txt")
        text_path.write_text("\n".join(texts), encoding="utf-8")
        # Save boxes
        boxes_json = out_dir / (image_path.stem + ".boxes.json")
        boxes_json.write_text(json.dumps([{"box":b, "text":t} for b,t in lines], ensure_ascii=False), encoding="utf-8")
        stats = dict(time_sec=done(), cpu_mem_mb=memory_usage_mb()-cpu0, gpu_mem_mb=max(0, gpu_snapshot()-gpu0))
        return dict(text_path=text_path, boxes_json=boxes_json, stats=stats)
