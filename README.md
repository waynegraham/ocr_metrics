# OCR Benchmark for Arabic Collections (PDF scans)

This repo benchmarks multiple OCR engines on scanned Arabic PDFs with diacritics.
It standardizes outputs (ALTO/hOCR/PAGE-XML where available), computes **CER/WER** and **normalized CER/WER**,
estimates **proxy line-level segmentation metrics**, and reports **throughput / memory**. Outputs include per-page/per-book CSVs and an HTML leaderboard with heatmaps.

## Engines (local-first)
- **Tesseract** (ara) — hOCR/ALTO supported
- **Kraken** (with model `10.5281/zenodo.7050295`) — PAGE-XML; ALTO via optional converter
- **PaddleOCR** (Arabic) — JSON/boxes; optional ALTO via exporter
- **EasyOCR** (Arabic) — JSON/boxes; optional ALTO
- **TrOCR (HuggingFace)** — text only; optional layout from external detector
- **Granite-Docling** — document understanding; optional text export

> By default, the CLI runs Tesseract and EasyOCR (minimal deps) and will attempt to run other engines if installed.

## Data layout
```
data/                               # put your PDFs here
  <book_id>.pdf
outputs/
  <book_id>/
    images/page_0001.png
    ocr/<engine>/page_0001.(alto.xml|hocr.html|page.xml|json|txt)
    text/<engine>/page_0001.txt
eval/
  consensus_gt/<book_id>/page_0001.txt
  metrics/per_page.csv
  metrics/per_book.csv
  report/index.html
metadata/books.csv                  # optional book_id,title,author,year
```

## Normalization for 'normalized' CER/WER
- NFC
- unify Hamza forms
- normalize Arabic-Indic digits
- keep diacritics and punctuation
- collapse multiple spaces to one

Adjustable in `configs/config.yaml`.

## Install (Ubuntu/WSL)
```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara poppler-utils
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional engines
# pip install kraken
# pip install "paddlepaddle-gpu" paddleocr
# pip install easyocr
# pip install "transformers[sentencepiece]" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# pip install docling
```

## Running
```bash
source .venv/bin/activate
python -m ocr_benchmark.main \  --data_dir data \  --out_dir outputs \  --eval_dir eval \  --engines tesseract easyocr kraken paddleocr trocr docling \  --dpi 300 \  --max_pages 0        # 0 = all pages
```

- For speed/memory logging, ensure NVIDIA drivers are visible to WSL and `nvidia-smi` is available.
- GPU is used where engines support it (PaddleOCR/TrOCR/Kraken).

## Reports
- CSVs: `eval/metrics/`
- HTML: `eval/report/index.html` with leaderboards and heatmaps.

## Notes on Segmentation Metrics (Proxy)
Without human GT boxes, we compute **consensus line-level layout** across engines and report IoU/F1 vs. the consensus (proxy, not absolute).

## License
MIT
