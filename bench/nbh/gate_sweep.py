"""Offline sweep of the image pipeline's keep gate on raw dumps (bench.nbh.detect raw: every verified hand with its
det_score / presence / side_score): per set, recall of the kept hands, false positives per fully annotated image and AP
(fused score) for the released gate (det >= 0.05, presence >= 0.5, sqrt(det * presence) >= 0.25) and variants (lower det
conf / fused threshold, a minimum side_score of the kept handedness hypothesis).

    python -m bench.nbh.gate_sweep --set nbh=ann.json:raw.json --set shadow=ann.json:raw.json ... [--out sweep.json]
"""
import argparse
import itertools
import json

import numpy as np

from bench.det_eval import ap, load_ann, score

DETS = (0.01, 0.02, 0.05)
FUSED = (0.1, 0.15, 0.2, 0.25)
SIDES = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95)


def preds_for(raw, det_min, fused_min, side_min, pres_min=0.5):
    out = {}
    for k, d in raw.items():
        keep = []
        for b, s, r, ds, p, sd in zip(d["boxes"], d["scores"], d["right"], d["det_score"], d["presence"], d["side_score"]):
            if ds >= det_min and p >= pres_min and np.sqrt(ds * p) >= fused_min and sd >= side_min:
                keep.append(dict(box=b, score=float(np.sqrt(ds * p)), is_right=r))
        out[k] = keep
    return out


def metrics(recs, preds):
    G = score(recs, preds, group=lambda r, g: "subset:" + r["subset"], image_level=True)
    out = {}
    for name, g in G.items():
        n = len(g["gt"])
        rec = float(np.mean([h is not None for h in g["gt"]])) if n else float("nan")
        side = [h[1] for h in g["gt"] if h and h[1] is not None]
        fp = sum(1 for _, t in g["det"] if not t)
        out[name] = dict(hands=n, recall=rec, fp_per_img=fp / max(g["n_fa"], 1) if g["n_fa"] else float("nan"),
                         ap=ap(g["det"], g["n_gt_fa"]) if g["det"] else float("nan"),
                         handedness=float(np.mean(side)) if side else float("nan"))
    return out


def main(args):
    sets = {}
    for s in args.set:
        name, rest = s.split("=", 1)
        a, r = rest.split(":", 1)
        sets[name] = (load_ann(a)[1], json.load(open(r)))
    rows = []
    for det_min, fused_min, side_min in itertools.product(DETS, FUSED, SIDES):
        row = dict(det=det_min, fused=fused_min, side=side_min)
        for name, (recs, raw) in sets.items():
            m = metrics(recs, preds_for(raw, det_min, fused_min, side_min))
            row[name] = m
        rows.append(row)
    base = next(r for r in rows if r["det"] == 0.05 and r["fused"] == 0.25 and r["side"] == 0.0)
    print("released gate:", {n: {k: round(v, 3) for k, v in base[n]["all"].items()} for n in sets})
    print(f"{'det':>5} {'fused':>5} {'side':>5} " + " ".join(f"{n + ' R/FP':>18}" for n in sets) + "  unworn FP")
    for r in rows:
        cells = " ".join(f"{r[n]['all']['recall']:8.3f}/{r[n]['all']['fp_per_img']:<8.3f}" for n in sets)
        un = next((r[n].get("subset:unworn", {}).get("fp_per_img") for n in sets if "subset:unworn" in r[n]), float("nan"))
        print(f"{r['det']:5.2f} {r['fused']:5.2f} {r['side']:5.2f} {cells}  {un:.3f}")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--out", default="")
    main(p.parse_args())
