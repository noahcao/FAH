"""Hand boxes on a bench2d-format set for bench.det_eval --dets: the raw detector (every box >= --conf) or the hands the
FAH image pipeline keeps (its "score"), or (raw) every hand the pipeline verifies with its gates off (det_conf --conf,
presence / fused thresholds 0), with det_score / presence / side_score per hand for offline gate sweeps
(bench.nbh.gate_sweep).

    python -m bench.nbh.detect det --ann datasets/not_bare_hands/annotations.json --img_root $DATA_ROOT/not_bare_hands \
        --out out/nbh_det.json [--weights shared/detector.pt] [--conf 0.01] [--imgsz 640]
    python -m bench.nbh.detect pipe --ann ... --img_root ... --out out/nbh_pipe.json [--model fah]
    python -m bench.nbh.detect raw --ann ... --img_root ... --out out/nbh_raw.json [--model fah] [--conf 0.01]
(--weights: another detector checkpoint, also for pipe / raw)
"""
import argparse
import json
import os

import cv2
import numpy as np


def main(args):
    ann = json.load(open(args.ann))
    if args.mode == "det":
        from fah.detector import WiLoRHandDetector
        weights = args.weights or os.path.join(os.environ.get("FAH_WEIGHTS", os.path.expanduser("~/.cache/fah/weights")), "shared", "detector.pt")
        det = WiLoRHandDetector(weights=weights, device=args.device, conf=args.conf, fast=not args.ultralytics, imgsz=args.imgsz)
    elif args.mode == "pipe":
        import fah
        model = fah.load(args.model, mode="image", mesh="none", **({"detector_weights": args.weights} if args.weights else {}))
    else:
        import fah
        model = fah.load(args.model, mode="image", mesh="none", det_conf=args.conf, presence_thresh=0.0, fuse_thresh=0.0,
                         **({"detector_weights": args.weights} if args.weights else {}))
        est, seen = model.method.est, []  # the output hands drop det_score / presence / side_score: read them off the estimator's hands
        run = est.process_image

        def hooked(*a, **k):
            hs = run(*a, **k)
            seen.extend(hs)
            return hs
        est.process_image = hooked
    out = {}
    for r in ann["images"]:
        img = cv2.imread(os.path.join(args.img_root, r["file"]))
        if img is None:
            continue
        if args.mode == "det":
            b, s, side = det(img)
            out[r["id"]] = dict(boxes=np.round(b, 1).tolist(), scores=np.round(s, 4).tolist(), right=np.asarray(side).astype(bool).tolist())
        else:
            if args.mode == "raw":
                seen.clear()
            hs = model(img)
            out[r["id"]] = dict(boxes=[np.round(np.asarray(h["bbox"], np.float64), 1).tolist() for h in hs],
                                scores=[round(float(h["score"]), 4) for h in hs], right=[bool(h["is_right"]) for h in hs])
            if args.mode == "raw":
                src = []
                for h in hs:
                    b = np.asarray(h["bbox"], np.float64)
                    src.append(next((x for x in seen if x.get("is_right") == h["is_right"] and "det_score" in x
                                     and np.allclose(np.asarray(x["bbox"], np.float64), b)), {}))
                for k in ("det_score", "presence", "side_score"):
                    out[r["id"]][k] = [round(float(x.get(k, -1.0)), 4) for x in src]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print(len(out), "images ->", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["det", "pipe", "raw"])
    p.add_argument("--ann", required=True)
    p.add_argument("--img_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default="")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--ultralytics", action="store_true")
    p.add_argument("--model", default="fah")
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
