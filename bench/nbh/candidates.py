"""Hand candidates for labelling the not-bare-hands set (datasets/not_bare_hands): per image, SAM 3 text-prompt
instances ("hand", "gloved hand", "glove"), the released detector's raw boxes (confidence >= 0.01) and, for every
merged candidate box, the FAH pose network prompted with the box and both handedness hypotheses (2D joints, presence,
side score). The reviewer then accepts / rejects candidates on the sheets of bench.nbh.review.

    python -m bench.nbh.candidates sam3 --images list.json --img_root ROOT --out cands/      # SAM 3 environment
    python -m bench.nbh.candidates fah --images list.json --img_root ROOT --out cands/       # FAH (+ MANO_DIR)

list.json: [{"src": "oi", "file": "<name>.jpg", ...}, ...]; images are read from ROOT/<src>/<file>.
"""
import argparse
import json
import os

import cv2
import numpy as np

PROMPTS = ("hand", "gloved hand", "glove")


def load_list(args):
    items = json.load(open(args.images))
    return [dict(r, key=f"{r['src']}/{r['file']}", path=os.path.join(args.img_root, r["src"], r["file"])) for r in items]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    out = set()
    for line in open(path):
        try:
            out.add(json.loads(line)["key"])
        except json.JSONDecodeError:
            continue
    return out


def sam3_stage(args):
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    from train.build_det_seg import mask_to_polygon

    out = os.path.join(args.out, "sam3.jsonl")
    done = done_keys(out)
    model = build_sam3_image_model(load_from_HF=True)
    proc = Sam3Processor(model, confidence_threshold=args.min_score)
    f = open(out, "a")
    for r in load_list(args):
        if r["key"] in done:
            continue
        img = cv2.imread(r["path"])
        if img is None:
            continue
        H, W = img.shape[:2]
        rec = dict(key=r["key"], hw=[H, W], text={})
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = proc.set_image(torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1))
            for t in PROMPTS:
                st = proc.set_text_prompt(prompt=t, state=state)
                ms = st["masks"][:, 0].cpu().numpy() if len(st["masks"]) else np.zeros((0, H, W), bool)
                bs = st["boxes"].float().cpu().numpy()
                ss = st["scores"].float().cpu().numpy()
                inst = []
                for m, b, s in zip(ms, bs, ss):
                    poly = mask_to_polygon(m > 0)
                    if poly is not None:
                        inst.append(dict(box=[round(float(v), 1) for v in b], score=round(float(s), 4),
                                         area=int((m > 0).sum()), poly=poly.tolist()))
                rec["text"][t] = inst
                proc.reset_all_prompts(state)
        f.write(json.dumps(rec) + "\n")
        f.flush()
    f.close()


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


def merge(srcs, thr=0.5):
    """srcs: list of (box, source tag, score) in priority order -> merged candidates (first box of each cluster)."""
    out = []
    for b, tag, s in srcs:
        m = next((o for o in out if iou(o["box"], b) >= thr), None)
        if m is None:
            out.append(dict(box=[float(v) for v in b], srcs=[[tag, round(float(s), 3)]]))
        else:
            m["srcs"].append([tag, round(float(s), 3)])
    return out


def fah_stage(args):
    import fah
    from fah.detector import WiLoRHandDetector

    sam = {}
    sp = os.path.join(args.out, "sam3.jsonl")
    if os.path.exists(sp):
        for line in open(sp):
            r = json.loads(line)
            sam[r["key"]] = r
    out = os.path.join(args.out, "fah.jsonl")
    done = done_keys(out)
    weights = os.environ.get("FAH_WEIGHTS", os.path.expanduser("~/.cache/fah/weights"))
    det = WiLoRHandDetector(weights=os.path.join(weights, "shared", "detector.pt"), device="cuda", conf=0.01,
                            fast=True, imgsz=640)
    model = fah.load(args.model, mode="image", mesh="none")
    est = model.method.est
    f = open(out, "a")
    for r in load_list(args):
        if r["key"] in done:
            continue
        img = cv2.imread(r["path"])
        if img is None:
            continue
        H, W = img.shape[:2]
        b, s, side = det(img)
        pipe = model(img)
        srcs = [(h["bbox"], "fah", h["score"]) for h in pipe]
        S = sam.get(r["key"], {}).get("text", {})
        for t in PROMPTS:
            srcs += [(x["box"], "sam3:" + t, x["score"]) for x in S.get(t, []) if x["score"] >= args.min_score]
        srcs += [(bb, "det", ss) for bb, ss in zip(b.tolist(), s.tolist()) if ss >= 0.02]
        cands = [c for c in merge(srcs) if (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]) < 0.9 * H * W]
        for c in cands:
            x0, y0, x1, y1 = c["box"]
            p = 0.1 * max(x1 - x0, y1 - y0)
            box = np.array([[max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)]] * 2, np.float32)
            hs = est.process_image(img, boxes=box, is_right=np.array([True, False]))
            c["fah"] = [dict(is_right=bool(h["is_right"]), presence=round(float(h.get("presence", -1)), 4),
                             side_score=round(float(h.get("side_score", -1)), 4),
                             joints2d=np.round(np.asarray(h["keypoints_2d"] if "keypoints_2d" in h else h["joints2d"], np.float64), 1).tolist())
                        for h in hs]
        rec = dict(key=r["key"], hw=[H, W], det=dict(boxes=np.round(b, 1).tolist(), scores=np.round(s, 4).tolist(),
                                                      right=side.tolist()),
                   pipe=[dict(bbox=np.round(np.asarray(h["bbox"]), 1).tolist(), score=round(float(h["score"]), 4),
                              is_right=bool(h["is_right"])) for h in pipe],
                   cands=cands)
        f.write(json.dumps(rec) + "\n")
        f.flush()
    f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sam3", "fah"])
    p.add_argument("--images", required=True)
    p.add_argument("--img_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="fah")
    p.add_argument("--min_score", type=float, default=0.3)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"sam3": sam3_stage, "fah": fah_stage}[args.stage](args)
