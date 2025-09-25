import argparse, os, json
from pathlib import Path
from PIL import Image
import pandas as pd
from .rasterize import pdf_to_images
from .utils import ensure_dir, natural_sort_key
from .normalization import normalize_text
from .evaluation import cer, wer, tokenize_ar, consensus_vote, proxy_segmentation_metrics

# Adapters
from .adapters.tesseract_adapter import TesseractAdapter
from .adapters.easyocr_adapter import EasyOCRAdapter

# Optional adapters (import lazily)
def try_import_kraken():
    try:
        from .adapters.kraken_adapter import KrakenAdapter
        return KrakenAdapter
    except Exception:
        return None

def try_import_paddle():
    try:
        from .adapters.paddleocr_adapter import PaddleOCRAdapter
        return PaddleOCRAdapter
    except Exception:
        return None

def try_import_trocr():
    try:
        from .adapters.trocr_adapter import TrOcrAdapter
        return TrOcrAdapter
    except Exception:
        return None

def try_import_docling():
    try:
        from .adapters.docling_adapter import DoclingAdapter
        return DoclingAdapter
    except Exception:
        return None

def build_engine(name, device, kraken_model):
    name = name.lower()
    if name == "tesseract":
        return TesseractAdapter(device=device)
    if name == "easyocr":
        return EasyOCRAdapter(device=device)
    if name == "kraken":
        K = try_import_kraken()
        if K: return K(device=device, model_path=kraken_model)
    if name == "paddleocr":
        P = try_import_paddle()
        if P: return P(device=device)
    if name == "trocr":
        T = try_import_trocr()
        if T: return T(device=device)
    if name == "docling":
        D = try_import_docling()
        if D: return D(device=device)
    return None

def run_book(pdf_path: Path, args):
    book_id = pdf_path.stem
    img_dir = Path(args.out_dir) / book_id / "images"
    ensure_dir(img_dir)
    pages = pdf_to_images(pdf_path, img_dir, dpi=args.dpi, grayscale=True, max_pages=args.max_pages)

    engines = []
    for eng_name in args.engines:
        eng = build_engine(eng_name, device=args.device, kraken_model=args.kraken_model)
        if eng:
            engines.append(eng)
        else:
            print(f"[WARN] Engine {eng_name} not available or failed to init. Skipping.")

    per_page_records = []
    per_book_records = []

    # Storage for consensus pseudo-GT
    consensus_texts = {}

    for img_path in pages:
        page_id = img_path.stem
        engine_texts = {}
        line_boxes_by_engine = {}

        for eng in engines:
            ocr_dir = Path(args.out_dir) / book_id / "ocr" / eng.name
            res = eng.run_page(img_path, ocr_dir)
            # Collect text
            txt = ""
            if "text_path" in res and res["text_path"] and Path(res["text_path"]).exists():
                txt = Path(res["text_path"]).read_text(encoding="utf-8", errors="replace")
            engine_texts[eng.name] = txt

            # Collect line boxes if any
            boxes = []
            if "boxes_json" in res and res["boxes_json"] and Path(res["boxes_json"]).exists():
                import json
                items = json.loads(Path(res["boxes_json"]).read_text(encoding="utf-8"))
                for it in items:
                    boxes.append((tuple(it["box"]), it["text"]))
            line_boxes_by_engine[eng.name] = boxes

            # Write per-page stats line
            stats = res.get("stats", {})
            per_page_records.append(dict(
                book_id=book_id, page=page_id, engine=eng.name,
                time_sec=stats.get("time_sec", None),
                cpu_mem_mb=stats.get("cpu_mem_mb", None),
                gpu_mem_mb=stats.get("gpu_mem_mb", None),
            ))

        # Build consensus pseudo-GT for this page (using raw texts)
        texts = [t for t in engine_texts.values() if t is not None]
        consensus = consensus_vote(texts)
        consensus_texts[page_id] = consensus

        # Compute proxy segmentation metrics for this page
        seg = proxy_segmentation_metrics(line_boxes_by_engine)
        for eng_name, s in seg.items():
            per_page_records.append(dict(
                book_id=book_id, page=page_id, engine=eng_name,
                seg_precision=s["precision"], seg_recall=s["recall"], seg_f1=s["f1"],
                seg_tp=s["tp"], seg_fp=s["fp"], seg_fn=s["fn"], seg_consensus_lines=s["consensus_lines"]
            ))

        # For each engine, compute CER/WER vs consensus (raw and normalized)
        for eng_name, txt in engine_texts.items():
            ref = consensus
            hyp = txt
            # Raw
            c = cer(ref, hyp)
            w = wer(tokenize_ar(ref), tokenize_ar(hyp))
            # Normalized
            nref = normalize_text(ref, nfc=True, unify_hamza=True, normalize_digits=True,
                                  keep_diacritics=True, keep_punctuation=True, collapse_spaces=True)
            nhyp = normalize_text(hyp, nfc=True, unify_hamza=True, normalize_digits=True,
                                  keep_diacritics=True, keep_punctuation=True, collapse_spaces=True)
            nc = cer(nref, nhyp)
            nw = wer(tokenize_ar(nref), tokenize_ar(nhyp))
            per_page_records.append(dict(
                book_id=book_id, page=page_id, engine=eng_name,
                cer=c, wer=w, norm_cer=nc, norm_wer=nw
            ))

    # Aggregate per book
    dfp = pd.DataFrame(per_page_records)
    met_cols = ["cer","wer","norm_cer","norm_wer","seg_precision","seg_recall","seg_f1","time_sec","cpu_mem_mb","gpu_mem_mb"]
    agg = {c:"mean" for c in met_cols if c in dfp.columns}
    agg["engine"] = "first"
    agg_df = dfp.groupby(["book_id","engine"]).agg({c:"mean" for c in met_cols if c in dfp.columns}).reset_index()
    # add counts
    counts = dfp.groupby(["book_id","engine"]).size().reset_index(name="pages")
    dfb = agg_df.merge(counts, on=["book_id","engine"], how="left")

    return dfp, dfb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--engines", nargs="+", default=["tesseract","easyocr"])
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--max_pages", type=int, default=0, help="0 for all pages")
    ap.add_argument("--kraken_model", type=str, default=None, help="Path to Kraken model (e.g., Zenodo 7050295)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    eval_dir = Path(args.eval_dir)
    ensure_dir(out_dir); ensure_dir(eval_dir / "metrics"); ensure_dir(eval_dir / "consensus_gt")

    per_page_all = []
    per_book_all = []

    pdfs = sorted([p for p in data_dir.glob("*.pdf")], key=lambda p: p.name.lower())
    for pdf in pdfs:
        dfp, dfb = run_book(pdf, args)
        per_page_all.append(dfp); per_book_all.append(dfb)

    if per_page_all:
        dfp = pd.concat(per_page_all, ignore_index=True)
        dfb = pd.concat(per_book_all, ignore_index=True)
        per_page_csv = eval_dir / "metrics" / "per_page.csv"
        per_book_csv = eval_dir / "metrics" / "per_book.csv"
        dfp.to_csv(per_page_csv, index=False)
        dfb.to_csv(per_book_csv, index=False)

        # HTML report
        from .reporting import emit_report
        report_html = eval_dir / "report" / "index.html"
        emit_report(str(per_page_csv), str(per_book_csv), str(report_html))
        print(f"[OK] Wrote report to {report_html}")
    else:
        print("[WARN] No PDFs found or no results.")

if __name__ == "__main__":
    main()
