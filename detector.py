"""Tiled detection (our small-object method) and scoring. Used by the notebook and the app."""
import numpy as np
import torch
from torchvision.ops import box_iou, nms

TILE, OVERLAP = 640, 128


def tile_starts(length, tile=TILE, overlap=OVERLAP):
    """Left/top positions of tiles. The last tile is pushed back to touch the edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, tile - overlap))
    return starts + [length - tile]


def predict_tiled(model, img, conf=0.05, batch=16):
    """img: PIL RGB. Returns (N,5) array: x1,y1,x2,y2,score in full-photo pixels."""
    w, h = img.size
    offsets = [(x, y) for y in tile_starts(h) for x in tile_starts(w)]
    found = []
    for i in range(0, len(offsets), batch):
        chunk = offsets[i:i + batch]
        tiles = [img.crop((x, y, min(x + TILE, w), min(y + TILE, h))) for x, y in chunk]
        for (x, y), r in zip(chunk, model.predict(tiles, imgsz=TILE, conf=conf, verbose=False)):
            for box, score in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()):
                found.append([box[0] + x, box[1] + y, box[2] + x, box[3] + y, score])
    if not found:
        return np.zeros((0, 5))
    d = torch.tensor(found)
    keep = nms(d[:, :4], d[:, 4], 0.45)  # remove duplicates from overlapping tiles
    return d[keep].numpy()


def predict_full(model, img, conf=0.05):
    """Baseline: whole photo shrunk to 640."""
    r = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
    return np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]], 1)


def match(preds, truth, iou_thr=0.5):
    """Greedy matching, best score first. Returns (is_true_positive, truth_was_found, sorted_preds)."""
    preds = preds[np.argsort(-preds[:, 4])]
    tp, found = np.zeros(len(preds), bool), np.zeros(len(truth), bool)
    if len(preds) and len(truth):
        iou = box_iou(torch.tensor(preds[:, :4]).float(), torch.tensor(truth).float()).numpy()
        for i in range(len(preds)):
            free = np.where(~found, iou[i], 0)
            j = free.argmax()
            if free[j] >= iou_thr:
                tp[i] = found[j] = True
    return tp, found, preds


def evaluate(all_preds, all_truth, thresholds=(0.05, 0.1, 0.25, 0.5)):
    """Returns (mAP@50, [(threshold, recall, precision), ...])."""
    n_truth = sum(len(t) for t in all_truth)
    scores, hits = [], []
    for p, t in zip(all_preds, all_truth):
        tp, _, p = match(p, t)
        scores += p[:, 4].tolist()
        hits += tp.tolist()
    scores, hits = np.array(scores), np.array(hits, bool)
    order = np.argsort(-scores)
    cum = np.cumsum(hits[order])
    recall = cum / max(n_truth, 1)
    precision = cum / np.arange(1, len(cum) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate([[0], recall])) * envelope))
    rows = []
    for t in thresholds:
        sel = scores >= t
        good = hits[sel].sum()
        r = good / max(n_truth, 1)
        pr = good / max(sel.sum(), 1)
        rows.append((t, r, pr))
    return ap, rows
