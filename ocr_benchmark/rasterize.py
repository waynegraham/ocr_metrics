from pdf2image import convert_from_path
from pathlib import Path
from .utils import ensure_dir

def pdf_to_images(pdf_path: Path, out_dir: Path, dpi=300, grayscale=True, max_pages=0):
    ensure_dir(out_dir)
    images = convert_from_path(str(pdf_path), dpi=dpi, grayscale=grayscale)
    paths = []
    for i, img in enumerate(images, start=1):
        if max_pages and i > max_pages:
            break
        p = out_dir / f"page_{i:04d}.png"
        img.save(p)
        paths.append(p)
    return paths
