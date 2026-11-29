"""Review sheets for the not-bare-hands labels: each image with its numbered merged candidates (bench.nbh.candidates),
the FAH 2D joints of the more present handedness hypothesis, a 10 % grid (for boxes of hands no candidate found) and
per candidate "<id> <R|L><presence> <sources>". The reviewer writes one line per image into a decisions file:

    <sheet index>: <id><r|l|?> ... [+x0,y0,x1,y1,<r|l|?>] [partial]     e.g.  "12: 0r 3l +0.40,0.10,0.55,0.30,r"

(ids of accepted candidates with their side, extra boxes as fractions of the image, `partial` = not every hand
labelled; "-" = no hand). bench.nbh.assemble turns the decisions into annotations.

    python -m bench.nbh.review --cands cands/fah.jsonl --img_root ROOT --out sheets/ [--per_sheet 6]
"""
import argparse
import json
import os

import cv2
import numpy as np

COLS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255),
        (128, 0, 255), (0, 255, 128), (255, 128, 0)]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13),
         (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
ABBR = {"fah": "F", "det": "D", "sam3:hand": "Sh", "sam3:gloved hand": "Sg", "sam3:glove": "Sv"}


def best(c):
    h = max(c.get("fah", []), key=lambda h: h["presence"], default=None)
    return h


def tile(img, rec, title, size=620):
    H, W = img.shape[:2]
    s = size / max(H, W)
    im = cv2.resize(img, (int(W * s), int(H * s)))
    for k in range(1, 10):  # 10 % grid
        x, y = int(k * W * s / 10), int(k * H * s / 10)
        cv2.line(im, (x, 0), (x, im.shape[0]), (200, 200, 200), 1)
        cv2.line(im, (0, y), (im.shape[1], y), (200, 200, 200), 1)
    lines = []
    for i, c in enumerate(rec["cands"]):
        col = COLS[i % len(COLS)]
        b = (np.array(c["box"]) * s).astype(int)
        cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), col, 2)
        h = best(c)
        if h is not None and h["presence"] >= 0.3:
            j = np.asarray(h["joints2d"]) * s
            for a, z in BONES:
                cv2.line(im, tuple(j[a].astype(int)), tuple(j[z].astype(int)), col, 1)
        tx, ty = int(np.clip(b[0], 0, im.shape[1] - 22)), int(np.clip(b[1] - 4 if b[1] > 18 else b[3] + 16, 14, im.shape[0] - 2))
        cv2.putText(im, str(i), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4)
        cv2.putText(im, str(i), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        tags = ",".join(sorted({ABBR.get(t, t) for t, _ in c["srcs"]}))
        dsc = max([v for t, v in c["srcs"] if t == "det"], default=0)
        side = "?" if h is None else ("R" if h["is_right"] else "L")
        lines.append((col, f"{i} {side}{0 if h is None else h['presence']:.2f} d{dsc:.2f} {tags}"))
    rows = max(1, (len(lines) + 2) // 3)
    cs = size // 6  # zoomed crop of each candidate (2.5x its box, its own box drawn), 6 per row
    crow = (len(rec["cands"]) + 5) // 6
    t = np.full((size + 24 + 18 * rows + cs * crow, size, 3), 255, np.uint8)
    t[:im.shape[0], :im.shape[1]] = im
    for i, c in enumerate(rec["cands"]):
        x0, y0, x1, y1 = c["box"]
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, 8) * 1.25
        X0, Y0, X1, Y1 = int(max(0, cx - r)), int(max(0, cy - r)), int(min(W, cx + r)), int(min(H, cy + r))
        crop = img[Y0:Y1, X0:X1].copy()
        if crop.size == 0:
            continue
        cv2.rectangle(crop, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), COLS[i % len(COLS)], max(1, int(2 * crop.shape[1] / cs)))
        f = cs / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f))))
        oy, ox = size + 24 + 18 * rows + cs * (i // 6), cs * (i % 6)
        t[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        cv2.putText(t, str(i), (ox + 3, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 4)
        cv2.putText(t, str(i), (ox + 3, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLS[i % len(COLS)], 2)
    cv2.putText(t, title, (4, size + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    for k, (col, txt) in enumerate(lines):
        cv2.putText(t, txt, (4 + (k % 3) * (size // 3), size + 38 + 18 * (k // 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
    return t


def main(args):
    recs = [json.loads(line) for line in open(args.cands)]
    os.makedirs(args.out, exist_ok=True)
    index = []
    for s0 in range(0, len(recs), args.per_sheet):
        tiles = []
        for k, rec in enumerate(recs[s0:s0 + args.per_sheet]):
            img = cv2.imread(os.path.join(args.img_root, rec["key"]))
            tiles.append(tile(img, rec, f"{s0 + k}  {rec['key'][:40]}"))
            index.append(dict(i=s0 + k, key=rec["key"]))
        h = max(x.shape[0] for x in tiles)
        tiles = [np.vstack([x, np.full((h - x.shape[0], x.shape[1], 3), 255, np.uint8)]) for x in tiles]
        while len(tiles) % 3:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(os.path.join(args.out, f"sheet_{s0:04d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    json.dump(index, open(os.path.join(args.out, "index.json"), "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cands", required=True)
    p.add_argument("--img_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_sheet", type=int, default=6)
    main(p.parse_args())
