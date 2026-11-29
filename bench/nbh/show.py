"""Contact sheets of a bench2d-format set with hand-extent boxes (datasets/not_bare_hands) for a human review of the
final labels: numbered hand boxes (red = right, blue = left, yellow = side unknown, grey = ignore), the image index,
id, subset, covering and "partial" when not fully annotated. Optional --dets overlays a detector dump (thin green,
score >= --conf) to see misses and false positives.

    python -m bench.nbh.show --ann datasets/not_bare_hands/annotations.json --img_root ROOT --out /tmp/nbh_show [--dets x.json]
"""
import argparse
import json
import os

import cv2
import numpy as np

COL = {True: (0, 0, 255), False: (255, 0, 0), None: (0, 200, 255)}


def tile(img, r, i, dets, conf, size):
    H, W = img.shape[:2]
    s = size / max(H, W)
    im = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    if dets is not None:
        for b, sc in zip(dets.get("boxes", []), dets.get("scores", [])):
            if sc >= conf:
                b = (np.array(b) * s).astype(int)
                cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 220, 0), 1)
    for k, h in enumerate(r["hands"]):
        b = (np.array(h["box"]) * s).astype(int)
        ign = h.get("det_status") == "ignore"
        col = (150, 150, 150) if ign else COL[h.get("is_right")]
        cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), col, 2)
        tx, ty = int(np.clip(b[0], 0, im.shape[1] - 20)), int(np.clip(b[1] - 4 if b[1] > 16 else b[3] + 14, 12, im.shape[0] - 2))
        cv2.putText(im, str(k), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
        cv2.putText(im, str(k), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    t = np.full((size + 36, size, 3), 255, np.uint8)
    t[:im.shape[0], :im.shape[1]] = im
    cov = r.get("tags", {}).get("covering")
    cv2.putText(t, f"{i}  {r['id'][:34]}", (3, size + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(t, f"{r['subset']} | {cov} | {len(r['hands'])} hands{'' if r['fully_annotated'] else ' | partial'}",
                (3, size + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160) if not r["fully_annotated"] else (0, 0, 0), 1)
    return t


def main(args):
    ann = json.load(open(args.ann))
    dets = json.load(open(args.dets)) if args.dets else None
    os.makedirs(args.out, exist_ok=True)
    index, tiles, n = [], [], 0
    for i, r in enumerate(ann["images"]):
        img = cv2.imread(os.path.join(args.img_root, r["file"]))
        if img is None:
            continue
        tiles.append(tile(img, r, i, None if dets is None else dets.get(r["id"], {}), args.conf, args.size))
        index.append(dict(i=i, id=r["id"], sheet=n))
        if len(tiles) == args.per_sheet or i == len(ann["images"]) - 1:
            while len(tiles) % args.cols:
                tiles.append(np.full_like(tiles[0], 255))
            sheet = np.vstack([np.hstack(tiles[k:k + args.cols]) for k in range(0, len(tiles), args.cols)])
            cv2.imwrite(os.path.join(args.out, f"sheet_{n:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
            tiles, n = [], n + 1
    json.dump(index, open(os.path.join(args.out, "index.json"), "w"))
    print(n, "sheets ->", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ann", required=True)
    p.add_argument("--img_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dets", default="")
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--per_sheet", type=int, default=12)
    main(p.parse_args())
