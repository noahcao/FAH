"""Hand detection scores (boxes) of a bench2d-format set with hand-extent boxes (datasets/not_bare_hands): recall at
fixed confidences, AP and the best F1, per subset and hand size, for raw detector outputs or the hands of a pipeline run.

GT box per hand: "box" (the visible hand extent, glove or tool included, to the wrist), else the keypoint box "bbox".
Hands with "det_status" ignore (or status ignore / needs_label without a "box") are neither scored nor false positives
(an unmatched prediction whose box lies mostly inside one is dropped); precision / AP count only images marked fully_annotated.
A prediction matches a GT hand at IoU >= --iou (greedy by score); --loose also accepts a prediction box whose centre is
in the GT box and that covers >= 0.5 of it and has >= 0.5 of its own area inside it (detector box conventions differ in
forearm / padding). Predictions:

    --dets x.json        {image id or file name: {"boxes": [[x0, y0, x1, y1], ...], "scores": [...], "right": [...]}}
                         (bench.nbh_detect)
    --runs <run dir>     bench.run --dataset bench2d pickles: the pipeline's kept hands ("bbox", "score")

    python -m bench.det_eval --ann datasets/not_bare_hands/annotations.json --dets out/nbh_det.json
    python -m bench.det_eval --ann $DATA_ROOT/not_bare_hands/annotations.json --runs $RESULTS/bench2d/nbh-fah-l
"""
import argparse
import glob
import json
import os
import pickle
from collections import defaultdict

import numpy as np

CONFS = (0.05, 0.1, 0.3, 0.5)
SIZES = ((0, 32), (32, 96), (96, 1e9))  # sqrt(box area) in pixels


def iou_mat(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa, ab = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-9), inter / np.maximum(aa[:, None], 1e-9), \
        inter / np.maximum(ab[None], 1e-9)


def ok_mat(gt, pred, iou, loose):
    """(n_gt, n_pred) bool: pred j may match GT i."""
    I, cov_g, cov_p = iou_mat(gt, pred)
    ok = I >= iou
    if loose and len(gt) and len(pred):
        p = np.asarray(pred, np.float64).reshape(-1, 4)
        g = np.asarray(gt, np.float64).reshape(-1, 4)
        cx, cy = (p[:, 0] + p[:, 2]) / 2, (p[:, 1] + p[:, 3]) / 2
        inside = (cx[None] >= g[:, :1]) & (cx[None] <= g[:, 2:3]) & (cy[None] >= g[:, 1:2]) & (cy[None] <= g[:, 3:4])
        ok |= inside & (cov_g >= 0.5) & (cov_p >= 0.5)
    return ok, I


def load_ann(path):
    ann = json.load(open(path))
    recs = {}
    for r in ann["images"]:
        gt, ign = [], []
        for h in r["hands"]:
            box = h.get("box") or h.get("bbox")
            skip = h.get("det_status", "ignore" if (h.get("status") in ("ignore", "needs_label") and not h.get("box")) else "scored")
            (ign if skip == "ignore" else gt).append(dict(box=box, is_right=h.get("is_right"), tags=h.get("tags", {})))
        recs[r["id"]] = dict(rec=r, gt=gt, ign=ign)
    return ann, recs


def load_preds(args, recs):
    by_file = {os.path.basename(v["rec"]["file"]): k for k, v in recs.items()}
    out = {}
    if args.dets:
        for k, d in json.load(open(args.dets)).items():
            key = k if k in recs else by_file.get(os.path.basename(k))
            if key is not None:
                out[key] = [dict(box=b, score=float(s), is_right=bool(r)) for b, s, r in zip(d["boxes"], d["scores"], d.get("right", [None] * len(d["boxes"])))]
    else:
        for path in sorted(glob.glob(os.path.join(args.runs, "*.pkl"))):
            for fr in pickle.load(open(path, "rb"))["frames"]:
                if fr["key"] in recs:
                    out[fr["key"]] = [dict(box=list(map(float, p["bbox"])), score=float(p.get("score", 1.0)), is_right=p.get("is_right"))
                                      for p in fr["pred"] if p.get("bbox") is not None]
    return out


def score(recs, preds, iou=0.5, loose=False, group=lambda r, g: "all", image_level=False):
    """Per group: matched (score, side ok) of each GT hand, the scored predictions for AP (score, is TP) of fully
    annotated images (also per group when the grouping is per image), image counts."""
    G = defaultdict(lambda: dict(gt=[], det=[], n_img=0, n_fa=0, n_gt_fa=0))
    for key, v in recs.items():
        r, gts = v["rec"], v["gt"]
        P = sorted(preds.get(key, []), key=lambda p: -p["score"])
        ok, I = ok_mat(np.array([g["box"] for g in gts]).reshape(-1, 4), np.array([p["box"] for p in P]).reshape(-1, 4), iou, loose)
        taken = np.zeros(len(gts), bool)
        hit = [None] * len(gts)
        tp = np.zeros(len(P), bool)
        for j in range(len(P)):  # greedy by score, best IoU among free GT hands
            c = np.where(ok[:, j] & ~taken)[0]
            if len(c):
                i = c[np.argmax(I[c, j])]
                taken[i], tp[j] = True, True
                side = None if gts[i]["is_right"] is None or P[j]["is_right"] is None else gts[i]["is_right"] == P[j]["is_right"]
                hit[i] = (P[j]["score"], side)
        keep = np.ones(len(P), bool)
        if v["ign"] and P:  # scored hands are matched first; only unmatched predictions mostly inside an ignored hand are dropped
            _, _, cov_p = iou_mat(np.array([i["box"] for i in v["ign"]]), np.array([p["box"] for p in P]))
            keep = tp | (cov_p.max(0) < 0.5)
        groups = {"all", group(r, None)} if image_level else {"all"}
        for i, g in enumerate(gts):
            for name in ("all", group(r, g)):
                G[name]["gt"].append(hit[i])
                G[name]["n_gt_fa"] += int(bool(r.get("fully_annotated")))
                groups.add(name)
        for name in groups:
            G[name]["n_img"] += 1
            if r.get("fully_annotated"):
                G[name]["n_fa"] += 1
        if r.get("fully_annotated"):
            for name in ({"all", group(r, None)} if image_level else {"all"}):
                G[name]["det"] += [(p["score"], bool(t)) for p, t, k in zip(P, tp, keep) if k]
    return G


def ap(det, n_gt):
    if not det or not n_gt:
        return float("nan")
    s = np.array(sorted(det, key=lambda x: -x[0]))
    tp = s[:, 1].astype(bool)
    rec, prec = np.cumsum(tp) / n_gt, np.cumsum(tp) / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(prec, rec) + rec[0] * prec[0]) if len(rec) else float("nan")


def summarise(G):
    out = {}
    for name, g in sorted(G.items()):
        n = len(g["gt"])
        sc = np.array([h[0] if h else -1.0 for h in g["gt"]])
        side = [h[1] for h in g["gt"] if h and h[1] is not None]
        o = dict(hands=n, images=g["n_img"], max_recall=float((sc >= 0).mean()) if n else float("nan"),
                 handedness=float(np.mean(side)) if side else float("nan"))
        for c in CONFS:
            o[f"recall@{c}"] = float((sc >= c).mean()) if n else float("nan")
        if g["det"]:
            d = np.array(g["det"])
            o["ap"] = ap(g["det"], g["n_gt_fa"])
            for c in CONFS:
                o[f"fp_per_img@{c}"] = float(((d[:, 0] >= c) & (d[:, 1] == 0)).sum() / max(g["n_fa"], 1))
        out[name] = o
    return out


def size_name(g):
    b = g["box"]
    s = np.sqrt(max(b[2] - b[0], 0) * max(b[3] - b[1], 0))
    return next(f"size_{int(a)}-{int(z) if z < 1e9 else 'inf'}" for a, z in SIZES if a <= s < z)


def main(args):
    ann, recs = load_ann(args.ann)
    preds = load_preds(args, recs)
    missing = [k for k in recs if k not in preds]
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} images without predictions (first: {missing[:3]}); --allow_missing to score them as empty")
    res = {}
    for gname, fn in (("subset", lambda r, g: "subset:" + r["subset"]), ("covering", lambda r, g: "covering:" + str(g["tags"].get("covering", "?"))),
                      ("size", lambda r, g: size_name(g)), ("view", lambda r, g: "view:" + str(g["tags"].get("view", r.get("tags", {}).get("view", "?"))))):
        s = summarise(score(recs, preds, args.iou, args.loose, fn, image_level=gname == "subset"))
        res.update({k: v for k, v in s.items() if k != "all" or gname == "subset"})
    out = dict(ann=args.ann, preds=args.dets or args.runs, iou=args.iou, loose=args.loose, missing=len(missing), metrics=res)
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    cols = ["hands", "max_recall"] + [f"recall@{c}" for c in CONFS] + ["handedness"]
    print(f"{'group':28s} " + " ".join(f"{c:>11s}" for c in cols))
    for k, v in res.items():
        print(f"{k:28s} " + " ".join(f"{v[c]:11.3f}" if isinstance(v[c], float) else f"{v[c]:11d}" for c in cols))
    for k, a in res.items():
        if "fp_per_img@0.05" in a:
            print(f"{k:28s} AP {a.get('ap', float('nan')):.3f} | FP/img " + " ".join(f"@{c}: {a[f'fp_per_img@{c}']:.3f}" for c in CONFS))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ann", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dets", default="")
    g.add_argument("--runs", default="")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--loose", action="store_true")
    p.add_argument("--allow_missing", action="store_true")
    p.add_argument("--out", default="")
    main(p.parse_args())
