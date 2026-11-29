"""Assemble the not-bare-hands set (datasets/not_bare_hands) from the review decisions (bench.nbh.review) over the
merged candidates (bench.nbh.candidates): annotations.json (bench2d format plus a hand-extent "box" per hand, scored by
bench.det_eval) and images.jsonl (licence, author, page, SHA-256 and download recipe of every image, for
datasets/fetch_images.py).

Decision line per image: "<sheet index>: <tokens>" with tokens
    <id>[r|l|?]               accepted candidate (no letter: the side of FAH's more present hypothesis; ? = unknown)
    +x0,y0,x1,y1,<r|l|?>      extra hand box, fractions of the image
    ~<id>                     ignore region (neither scored nor a false positive)
    partial                   not every hand is labelled (fully_annotated false)
    -                         no hand (fully annotated, zero hands)     skip / dup: the image is dropped

Hand box: the SAM 3 instance mask matching the candidate (IoU >= 0.5, any prompt), cut at the wrist along FAH's wrist ->
middle-MCP axis (bench.seg.evaluate_hand.cut_arm) when FAH's joints are plausible, else the candidate box. kp2d are
FAH-L's joints for the chosen side and are not reviewed (status needs_label: pose is not scored on this set).
Near-duplicate images (difference hash) are reported and the later copy is dropped.

    python -m bench.nbh.assemble --images list.json --cands cands/ --index sheets/index.json --decisions d.txt \
        --img_root ROOT --oi_meta oi_meta.json --ov_meta candidates.json --out datasets/not_bare_hands
"""
import argparse
import hashlib
import json
import os
import re
from collections import Counter

import cv2
import numpy as np

from bench.seg.evaluate_hand import cut_arm

ACC = re.compile(r"^(\d+)([rl?]?)$")
EXTRA = re.compile(r"^\+([\d.]+),([\d.]+),([\d.]+),([\d.]+),([rl?])$")
IGN = re.compile(r"^~(\d+)$")
CC = {"by": "CC BY", "by-sa": "CC BY-SA", "by-nd": "CC BY-ND", "cc0": "CC0", "pdm": "Public Domain Mark"}


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


def parse(path):
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        i, toks = line.split(":", 1)
        d = dict(acc=[], extra=[], ign=[], partial=False, drop=None, neg=False)
        for t in toks.split():
            if t in ("skip", "dup"):
                d["drop"] = t
            elif t == "-":
                d["neg"] = True
            elif t == "partial":
                d["partial"] = True
            elif ACC.match(t):
                m = ACC.match(t)
                d["acc"].append((int(m.group(1)), m.group(2)))
            elif EXTRA.match(t):
                m = EXTRA.match(t)
                d["extra"].append(([float(m.group(k)) for k in range(1, 5)], m.group(5)))
            elif IGN.match(t):
                d["ign"].append(int(IGN.match(t).group(1)))
            else:
                raise SystemExit(f"bad token {t!r} in line {line!r}")
        out[int(i)] = d
    return out


def side(tok):
    return {"r": True, "l": False}.get(tok)


def sam_mask(rec, box, hw):
    best, bi = None, 0.5
    for t, inst in rec.get("text", {}).items():
        for x in inst:
            v = iou(x["box"], box)
            if v >= bi:
                best, bi = x, v
    if best is None:
        return None, None
    m = np.zeros(hw, np.uint8)
    cv2.fillPoly(m, [np.asarray(best["poly"], np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool), best


def mask_box(m):
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def hand_from_cand(c, tok, sam, hw, stats):
    hyps = c.get("fah", [])
    want = side(tok)
    if want is None:
        h = max(hyps, key=lambda x: x["presence"])
        is_right = h["is_right"] if tok == "" else None
    else:
        h = next(x for x in hyps if x["is_right"] == want)
        is_right = want
    kp = np.asarray(h["joints2d"], np.float32)
    m, inst = sam_mask(sam, c["box"], hw)
    box, how = [float(v) for v in c["box"]], "cand"
    if m is not None and m.sum() >= 16:
        box, how = mask_box(m), "mask"
        if h["presence"] >= 0.5 and np.linalg.norm(kp[9] - kp[0]) >= 4:
            mc = cut_arm(m, kp)
            if mc.sum() >= 0.4 * m.sum():
                box, how = mask_box(mc), "mask_cut"
    stats[how] += 1
    kb = [float(kp[:, 0].min()), float(kp[:, 1].min()), float(kp[:, 0].max()), float(kp[:, 1].max())]
    return dict(is_right=is_right, kp2d=np.round(kp, 1).tolist(), vis=[1] * 21, bbox=[round(v, 1) for v in kb],
                box=[round(v, 1) for v in box], status="needs_label", det_status="scored", box_from=how,
                side_label="reviewed" if want is not None else ("fah" if tok == "" else "unknown"))


def dhash(img, n=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).reshape(-1)).tobytes()


def ham(a, b):
    return int(np.unpackbits(np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).sum())


def license_name(url):
    m = re.search(r"creativecommons.org/(licenses|publicdomain)/([a-z\-]+)/([\d.]+)", url or "")
    if not m:
        return url
    return f"{CC.get(m.group(2), m.group(2).upper())} {m.group(3)}"


def recipe(r, path, data, img, oi_meta, ov_meta):
    H, W = img.shape[:2]
    base = dict(file=f"images/{r['src']}/{r['file']}", sha256=hashlib.sha256(data).hexdigest(),
                pixels_md5=hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest(), bytes=len(data), width=W, height=H)
    stem = os.path.splitext(r["file"])[0]
    if r["src"] == "oi":
        m = oi_meta[stem]
        get = [{"open_images": f"{m['split']}/{stem}"},
               {"url": f"https://s3.amazonaws.com/open-images-dataset/{m['split']}/{stem}.jpg"}]
        if m.get("Thumbnail300KURL"):
            get.append({"url": re.sub(r"_z\.jpg$", "_b.jpg", m["Thumbnail300KURL"])})
        if m.get("OriginalURL"):
            get.append({"url": m["OriginalURL"], "jpeg": 95, "max_side": max(H, W)})
        return dict(base, source="Open Images V7 (Flickr)", license=license_name(m["License"]), license_url=m["License"],
                    author=m.get("Author"), title=m.get("Title"), page=m.get("OriginalLandingURL"),
                    open_images_id=f"{m['split']}/{stem}", get=get)
    m = ov_meta[stem]
    lic = f"{CC.get(m['license'], m['license'].upper())} {m.get('license_version') or ''}".strip()
    return dict(base, source=f"Openverse ({m.get('provider') or m.get('source')})", license=lic,
                license_url=m.get("license_url"), author=m.get("creator"), title=m.get("title"), page=m.get("page"),
                openverse_id=stem, get=[{"url": m["url"]}])


def main(args):
    items = json.load(open(args.images))
    by_key = {f"{r['src']}/{r['file']}": r for r in items}
    index = {x["i"]: x["key"] for x in json.load(open(args.index))}
    fah = {}
    for line in open(os.path.join(args.cands, "fah.jsonl")):
        x = json.loads(line)
        fah[x["key"]] = x
    sam = {}
    for line in open(os.path.join(args.cands, "sam3.jsonl")):
        x = json.loads(line)
        sam[x["key"]] = x
    dec = parse(args.decisions)
    missing = sorted(set(index) - set(dec))
    if missing:
        raise SystemExit(f"{len(missing)} images without a decision, first {missing[:10]}")
    oi_meta = json.load(open(args.oi_meta)) if args.oi_meta else {}
    ov_meta = json.load(open(args.ov_meta)) if args.ov_meta else {}
    images, recipes, seen, stats = [], [], [], Counter()
    for i in sorted(index):
        key, d = index[i], dec[i]
        if d["drop"]:
            stats[d["drop"]] += 1
            continue
        r, rec = by_key[key], fah[key]
        path = os.path.join(args.img_root, key)
        data = open(path, "rb").read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        h8 = dhash(img)
        dup = next((k for k, h in seen if ham(h, h8) <= args.dup_bits), None)
        if dup is not None:
            print(f"near duplicate: {key} ~ {dup} (dropped)")
            stats["near_dup"] += 1
            continue
        seen.append((key, h8))
        cands = rec["cands"]
        hands = []
        for cid, tok in d["acc"]:
            hd = hand_from_cand(cands[cid], tok, sam.get(key, {}), (H, W), stats)
            hd["tags"] = dict(covering=r.get("covering_hands", r.get("covering")), src=r["src"])
            hands.append(hd)
        for (x0, y0, x1, y1), tok in d["extra"]:
            b = [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)]
            hands.append(dict(is_right=side(tok), kp2d=None, vis=None, bbox=b, box=b, status="needs_label",
                              det_status="scored", box_from="manual", side_label="reviewed" if side(tok) is not None else "unknown",
                              tags=dict(covering=r.get("covering"), src=r["src"])))
            stats["manual"] += 1
        for cid in d["ign"]:
            b = [round(float(v), 1) for v in cands[cid]["box"]]
            hands.append(dict(is_right=None, kp2d=None, vis=None, bbox=b, box=b, status="ignore", det_status="ignore",
                              box_from="cand", tags=dict(covering=r.get("covering"), src=r["src"])))
        if d["neg"] and any(h["det_status"] == "scored" for h in hands):
            raise SystemExit(f"{i} {key}: '-' with accepted hands")
        subset = "unworn" if (r.get("unworn") or d["neg"]) and not any(h["det_status"] == "scored" for h in hands) else r.get("subset", "gloved")
        stem = os.path.splitext(r["file"])[0]
        images.append(dict(id=f"{r['src']}/{stem}", file=f"images/{r['src']}/{r['file']}", subset=subset, width=W, height=H,
                           K=None, fully_annotated=not d["partial"], tags=dict(src=r["src"], covering=r.get("covering")),
                           hands=hands))
        recipes.append(recipe(r, path, data, img, oi_meta, ov_meta))
    scored = [h for im in images for h in im["hands"] if h["det_status"] == "scored"]
    meta = dict(name="not_bare_hands", version=args.version,
                keypoints="OpenPose 21 (wrist, thumb1-4, index1-4, middle1-4, ring1-4, pinky1-4); FAH-L proposals, not reviewed",
                note="hands in gloves / mitts / with tools, plus unworn gloves (negatives). Detection benchmark: 'box' = visible hand "
                     "extent incl. glove to the wrist (bench.det_eval). kp2d are unreviewed FAH-L proposals (status "
                     "needs_label: pose is not scored). Test only.",
                stats=dict(images=len(images), hands=len(scored), ignore=sum(1 for im in images for h in im["hands"] if h["det_status"] == "ignore"),
                           fully_annotated=sum(im["fully_annotated"] for im in images),
                           subsets=dict(Counter(im["subset"] for im in images)),
                           covering=dict(Counter(h["tags"]["covering"] for h in scored)),
                           side=dict(Counter(h["side_label"] for h in scored)), box_from=dict(Counter(h["box_from"] for h in scored)),
                           sources=dict(Counter(im["tags"]["src"] for im in images))),
                images_list="images.jsonl", license="see LICENSE.md")
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(meta=meta, images=images), open(os.path.join(args.out, "annotations.json"), "w"))
    with open(os.path.join(args.out, "images.jsonl"), "w") as f:
        for x in recipes:
            f.write(json.dumps(x) + "\n")
    print(json.dumps(meta["stats"], indent=1))
    print(dict(stats))
    print("licences", dict(Counter(x["license"] for x in recipes)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--cands", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--img_root", required=True)
    p.add_argument("--oi_meta", default="")
    p.add_argument("--ov_meta", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--version", default="v1")
    p.add_argument("--dup_bits", type=int, default=4)
    main(p.parse_args())
