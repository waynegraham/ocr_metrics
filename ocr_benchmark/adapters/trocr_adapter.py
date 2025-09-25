# Requires: transformers, torch
from pathlib import Path
from .base import OCREngineAdapter
from ..utils import timeit, memory_usage_mb, gpu_snapshot
from PIL import Image

class TrOcrAdapter(OCREngineAdapter):
    name = "trocr"

    def __init__(self, device="cpu", model_name="microsoft/trocr-base-stage1"):
        super().__init__(device=device)
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device)

    def run_page(self, image_path: Path, out_dir: Path):
        import torch
        out_dir.mkdir(parents=True, exist_ok=True)
        done = timeit()
        cpu0 = memory_usage_mb()
        gpu0 = gpu_snapshot()
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)
        generated_ids = self.model.generate(pixel_values)
        txt = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        text_path = out_dir / (image_path.stem + ".txt")
        text_path.write_text(txt, encoding="utf-8")
        stats = dict(time_sec=done(), cpu_mem_mb=memory_usage_mb()-cpu0, gpu_mem_mb=max(0, gpu_snapshot()-gpu0))
        return dict(text_path=text_path, stats=stats)
