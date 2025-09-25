import os, time, subprocess, re, json, uuid, math, psutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

def sh(cmd: List[str], check=True, capture_output=True, text=True, env=None):
    return subprocess.run(cmd, check=check, capture_output=capture_output, text=text, env=env)

def timeit():
    t0 = time.perf_counter()
    def done():
        return time.perf_counter() - t0
    return done

def gpu_snapshot():
    try:
        out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).stdout.strip()
        vals = [int(x) for x in out.splitlines() if x.strip()]
        return max(vals) if vals else 0
    except Exception:
        return 0

def memory_usage_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024*1024)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_stem(p: Path):
    return p.stem.replace(" ", "_")

def natural_sort_key(s: str):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]
