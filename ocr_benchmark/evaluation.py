from typing import List, Dict, Tuple
import numpy as np
from rapidfuzz.distance import Levenshtein

def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))

def wer(ref_tokens: List[str], hyp_tokens: List[str]) -> float:
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return Levenshtein.distance(ref_tokens, hyp_tokens) / max(1, len(ref_tokens))

def consensus_vote(texts: List[str]) -> str:
    # Simple ROVER-like at character level by median string (min sum edit distance)
    if not texts:
        return ""
    best = texts[0]
    best_cost = float("inf")
    for t in texts:
        cost = sum(Levenshtein.distance(t, u) for u in texts)
        if cost < best_cost:
            best, best_cost = t, cost
    return best

def tokenize_ar(s: str) -> List[str]:
    # Whitespace tokenization for WER; can be replaced with smarter Arabic-aware tokenization
    return s.split()

def iou(boxA, boxB):
    # boxes as (x1,y1,x2,y2)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    union = areaA + areaB - inter if areaA + areaB - inter > 0 else 1
    return inter / union

def proxy_segmentation_metrics(lines_by_engine: Dict[str, List[Tuple[Tuple[int,int,int,int], str]]]):
    # Build consensus lines set by greedy matching of boxes across engines
    engines = list(lines_by_engine.keys())
    if not engines:
        return {}
    # Flatten all lines to form a pool, then cluster by IoU threshold
    pool = []
    for eng, lines in lines_by_engine.items():
        for (b, txt) in lines:
            pool.append((eng, b, txt))
    used = [False]*len(pool)
    clusters = []
    for i,(e_i,b_i,t_i) in enumerate(pool):
        if used[i]: continue
        cluster = [(e_i,b_i,t_i)]
        used[i] = True
        for j,(e_j,b_j,t_j) in enumerate(pool):
            if used[j]: continue
            if iou(b_i,b_j) >= 0.5:
                cluster.append((e_j,b_j,t_j))
                used[j] = True
        clusters.append(cluster)
    # Consensus boxes: average box per cluster
    consensus = []
    for c in clusters:
        xs1 = [b[0] for _,b,_ in c]; ys1 = [b[1] for _,b,_ in c]
        xs2 = [b[2] for _,b,_ in c]; ys2 = [b[3] for _,b,_ in c]
        cb = (int(np.mean(xs1)), int(np.mean(ys1)), int(np.mean(xs2)), int(np.mean(ys2)))
        consensus.append(cb)

    # For each engine, compute precision/recall/F1 against consensus via IoU>=0.5
    out = {}
    for eng, lines in lines_by_engine.items():
        boxes = [b for b,_ in lines]
        matched_cons = set()
        tp = 0
        for b in boxes:
            hit = False
            for idx,cb in enumerate(consensus):
                if iou(b,cb) >= 0.5 and idx not in matched_cons:
                    matched_cons.add(idx)
                    hit = True
                    break
            if hit: tp += 1
        fp = max(0, len(boxes) - tp)
        fn = max(0, len(consensus) - len(matched_cons))
        prec = tp / max(1, tp+fp)
        rec = tp / max(1, tp+fn)
        f1 = 2*prec*rec / max(1e-9, (prec+rec))
        out[eng] = dict(precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn, consensus_lines=len(consensus))
    return out
