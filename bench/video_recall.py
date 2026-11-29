"""Video recall of hands in FAH video / world mode (made for the internal UMI clips: eval only, never training data):
keyframes for labelling, runs of the video pipeline, and metrics: per-frame box recall / precision at IoU 0.5 on the
labelled keyframes, plus track flicker (on -> off switches per GT hand, GT boxes interpolated between keyframes) and
fragmentation (output track ids per GT hand).

    python -m bench.video_recall extract --clips clips.json --root $NBH/video_eval          # key/<clip>/<frame>.jpg + list.json
    python -m bench.nbh.candidates sam3 --images $R/list.json --img_root $R/key --out $R/cands   # then fah, bench.nbh.review
    python -m bench.video_recall sheets --root $R                                              # zoomed review sheets
    python -m bench.video_recall assemble --root $R --decisions $R/decisions.txt             # -> annotations.json
    python -m bench.video_recall run --root $R --name base [--mode world] [--method_args '{"vd_low": 0.01}']
    python -m bench.video_recall score --root $R --names base,low
    python -m bench.video_recall compare --root $R --names base,low          # paired bootstrap CIs of the differences
    python -m bench.video_recall dets --ann $A --img_root $I --out x.json --method_args '{...}'   # image mode, det_eval --dets
    python -m bench.video_recall hot3d --clips bench/splits/hot3d_bench.json --data_root $DATA/hot3d --root $H   # HOT3D GT

clips.json: [{"name", "video", "start", "n", "view"}] (frames start .. start + n - 1, keyframes every --every frames).
decisions.txt (sheet index of bench.nbh.review): "<i>: <cand id><r|l|?>[g] ... [+x0,y0,x1,y1,<r|l|?>[g]] [~<cand id>]
[~+x0,y0,x1,y1] [partial]" ("-": no hand; g: the hand holds a tool / UMI gripper; boxes as image fractions or pixels;
~: ignore region).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np


CLIP_K = {}  # HOT3D clip tar -> its rectified pinhole K (run uses it instead of the default focal)


def frames(video, start, n):
    if video.endswith(".tar"):  # HOT3D-Clips tar: rectified upright frames (bench.datasets.hot3d, needs hand_tracking_toolkit)
        from bench.datasets.hot3d import Hot3DClip

        clip = Hot3DClip(video, os.environ["MANO_DIR"])
        for i in range(start, min(start + n, len(clip))):
            f = clip.frame(i)
            CLIP_K[video] = f["K"]
            yield i, f["image"]
        return
    cap = cv2.VideoCapture(video)
    i = 0
    while i < start + n:
        ok, img = cap.read()
        if not ok:
            break
        if i >= start:
            yield i, img
        i += 1


def extract(args):
    clips = json.load(open(args.clips))
    items = []
    for c in clips:
        d = os.path.join(args.root, "key", c["name"])
        os.makedirs(d, exist_ok=True)
        for i, img in frames(c["video"], c["start"], c["n"]):
            if (i - c["start"]) % args.every == 0:
                cv2.imwrite(os.path.join(d, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                items.append(dict(src=c["name"], file=f"{i:05d}.jpg", clip=c["name"], frame=i))
    json.dump(clips, open(os.path.join(args.root, "clips.json"), "w"), indent=1)
    json.dump(items, open(os.path.join(args.root, "list.json"), "w"))
    print(len(items), "keyframes")


def zoom_sheets(args):
    """Review sheets zoomed onto the candidates (small hands): the indices and candidate ids of bench.nbh.review."""
    from bench.nbh.review import COLS, best

    recs = [json.loads(line) for line in open(os.path.join(args.root, "cands", "fah.jsonl"))]
    out = os.path.join(args.root, "zsheets")
    os.makedirs(out, exist_ok=True)
    tiles = []
    for i, rec in enumerate(recs):
        img = cv2.imread(os.path.join(args.root, "key", rec["key"]))
        H, W = img.shape[:2]
        bs = np.array([c["box"] for c in rec["cands"]]).reshape(-1, 4)
        if len(bs):
            x0, y0 = np.maximum(bs[:, :2].min(0) - 30, 0)
            x1, y1 = np.minimum(bs[:, 2:].max(0) + 30, [W, H])
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, 200), max(y1 - y0, 125)
        w, h = max(w, h * 1.6), max(h, w / 1.6)
        X0, Y0 = int(np.clip(cx - w / 2, 0, max(W - w, 0))), int(np.clip(cy - h / 2, 0, max(H - h, 0)))
        X1, Y1 = int(min(X0 + w, W)), int(min(Y0 + h, H))
        s = 900 / (X1 - X0)
        z = cv2.resize(img[Y0:Y1, X0:X1], (900, int((Y1 - Y0) * s)), interpolation=cv2.INTER_CUBIC)
        for k in range(1, 20):  # 5 % grid of the full image
            gx, gy = int((k * W / 20 - X0) * s), int((k * H / 20 - Y0) * s)
            if 0 < gx < z.shape[1]:
                cv2.line(z, (gx, 0), (gx, z.shape[0]), (170, 170, 170), 1)
            if 0 < gy < z.shape[0]:
                cv2.line(z, (0, gy), (z.shape[1], gy), (170, 170, 170), 1)
        lines = []
        for k, c in enumerate(rec["cands"]):
            col = COLS[k % len(COLS)]
            b = ((np.array(c["box"]) - [X0, Y0, X0, Y0]) * s).astype(int)
            cv2.rectangle(z, tuple(b[:2]), tuple(b[2:]), col, 1)
            cv2.putText(z, str(k), (int(b[0]) + 2, int(b[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
            cv2.putText(z, str(k), (int(b[0]) + 2, int(b[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            hb = best(c)
            dsc = max([v for t, v in c["srcs"] if t == "det"], default=0)
            tags = ",".join(sorted({t.replace("sam3:", "S") for t, _ in c["srcs"]}))
            lines.append((col, f"{k} {'?' if hb is None else 'RL'[not hb['is_right']]}{0 if hb is None else hb['presence']:.2f} d{dsc:.2f} {tags}"))
        t = np.full((z.shape[0] + 30 + 16 * ((len(lines) + 2) // 3), 900, 3), 255, np.uint8)
        t[:z.shape[0]] = z
        cv2.putText(t, f"{i}  {rec['key']}  crop x{X0}-{X1} y{Y0}-{Y1} of {W}x{H}", (4, z.shape[0] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        for k, (col, txt) in enumerate(lines):
            cv2.putText(t, txt, (4 + (k % 3) * 300, z.shape[0] + 40 + 16 * (k // 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        tiles.append(t)
    for s0 in range(0, len(tiles), args.per_sheet):
        ts = tiles[s0:s0 + args.per_sheet]
        h = max(x.shape[0] for x in ts)
        ts = [np.vstack([x, np.full((h - x.shape[0], 900, 3), 255, np.uint8)]) for x in ts]
        ts += [np.full_like(ts[0], 255)] * (len(ts) % 2)
        cv2.imwrite(os.path.join(out, f"zsheet_{s0:04d}.jpg"), np.vstack([np.hstack(ts[i:i + 2]) for i in range(0, len(ts), 2)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def parse_box(t, hw):
    v = [float(x) for x in t.split(",")[:4]]
    if max(v) <= 1.0:
        v = [v[0] * hw[1], v[1] * hw[0], v[2] * hw[1], v[3] * hw[0]]
    return v


def hand(box, s):
    side = {"r": True, "l": False}.get(s[:1])
    return dict(box=[round(float(x), 1) for x in box], is_right=side, tags=dict(covering="tool" if "g" in s[1:] else "bare"))


def assemble(args):
    cands = {}
    for line in open(os.path.join(args.root, "cands", "fah.jsonl")):
        r = json.loads(line)
        cands[r["key"]] = r
    index = {r["i"]: r["key"] for r in json.load(open(os.path.join(args.root, "sheets", "index.json")))}
    clips = {c["name"]: c for c in json.load(open(os.path.join(args.root, "clips.json")))}
    images = {}
    for line in open(args.decisions):
        line = line.split("#")[0].strip()
        if not line:
            continue
        i, rest = line.split(":", 1)
        key = index[int(i)]
        rec = cands[key]
        hw, cs = rec["hw"], rec["cands"]
        hands, full = [], True
        for t in rest.split():
            if t == "-":
                continue
            if t == "partial":
                full = False
            elif t.startswith("~+"):
                hands.append(dict(box=parse_box(t[2:], hw), is_right=None, tags={}, det_status="ignore"))
            elif t.startswith("~"):
                hands.append(dict(box=cs[int(t[1:])]["box"], is_right=None, tags={}, det_status="ignore"))
            elif t.startswith("+"):
                parts = t[1:].split(",")
                hands.append(hand(parse_box(t[1:], hw), parts[4] if len(parts) > 4 else "?"))
            else:
                k = int("".join(ch for ch in t if ch.isdigit()))
                hands.append(hand(cs[k]["box"], t[len(str(k)):]))
        clip, f = key.split("/")
        view = clips[clip].get("view", "?")
        for h in hands:
            h["tags"]["view"] = view
        images[key] = dict(id=key, file=key, subset=clip, clip=clip, frame=int(f.split(".")[0]), hw=hw, fully_annotated=full,
                           tags=dict(view=view), hands=hands)
    out = dict(images=[images[k] for k in sorted(images)])
    json.dump(out, open(os.path.join(args.root, "annotations.json"), "w"), indent=1)
    n = sum(1 for r in out["images"] for h in r["hands"] if h.get("det_status") != "ignore")
    print(len(images), "keyframes,", n, "hands")


def run(args):
    import fah
    from fah.estimator import default_cam_int
    from fah.world import place

    clips = json.load(open(os.path.join(args.root, "clips.json")))
    if args.clips:
        clips = [c for c in clips if c["name"] in args.clips.split(",")]
    over = json.loads(args.method_args)
    model = fah.load(args.model, mode=args.mode, mesh=args.mesh, **({"weights": args.weights} if args.weights else {}), **over)
    out_dir = os.path.join(args.root, "runs", args.name)
    os.makedirs(out_dir, exist_ok=True)
    dets = {}
    for c in clips:
        model.reset()
        fr, sec = [], 0.0
        for i, img in frames(c["video"], c["start"], c["n"]):
            t0 = time.perf_counter()
            K = CLIP_K[c["video"]] if c["video"] in CLIP_K else default_cam_int(*img.shape[:2])
            hs = model(img, K)
            sec += time.perf_counter() - t0
            if args.mode == "world":  # fixed third-person camera: T_world_cam = I (the placement path of world mode)
                place(hs, np.eye(4))
            src = getattr(model.method, "prev", None) or []
            if len(src) != len(hs):
                src = [{}] * len(hs)
            rec = []
            for h, s in zip(hs, src):
                kind = "fill" if h["score"] == 0.0 else "prop" if s.get("vd_prop") else "roi" if s.get("body_roi") else "low" if s.get("vd_low") else "det"
                j3 = np.asarray(h.get("joints3d_world", h["joints3d"]), np.float64)
                rec.append(dict(bbox=np.round(np.asarray(h["bbox"], np.float64), 2).tolist(), score=round(float(h["score"]), 5),
                                is_right=bool(h["is_right"]), track_id=h.get("track_id"), src=kind,
                                det=round(float(s.get("det_score", -1)), 5), pres=round(float(s.get("presence", -1)), 5),
                                wrist3d=np.round(j3[0], 5).tolist(), wrist2d=np.round(np.asarray(h["joints2d"], np.float64)[0], 2).tolist(),
                                joints2d=np.round(np.asarray(h["joints2d"], np.float64), 1).tolist(),
                                finite=bool(np.isfinite(j3).all()), **({"joints3d": np.round(j3, 5).tolist()} if args.save_j3d else {})))
            fr.append(dict(frame=i, hands=rec))
            if (i - c["start"]) % args.every == 0:
                dets[f"{c['name']}/{i:05d}.jpg"] = dict(boxes=[r["bbox"] for r in rec], scores=[r["score"] for r in rec],
                                                       right=[r["is_right"] for r in rec])
        json.dump(dict(clip=c["name"], mode=args.mode, args=over, frames=fr, sec=sec), open(os.path.join(out_dir, f"{c['name']}.json"), "w"))
        print(c["name"], len(fr), "frames", f"{len(fr) / max(sec, 1e-9):.1f} fps (model call)", flush=True)
    old = json.load(open(os.path.join(out_dir, "dets.json"))) if args.clips and os.path.exists(os.path.join(out_dir, "dets.json")) else {}
    json.dump(dict(old, **dets), open(os.path.join(out_dir, "dets.json"), "w"))


def iou(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa, ab = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-9), inter / np.maximum(ab[None], 1e-9)


def greedy(gt, pred, thr, order=None):
    """GT index matched by each prediction (-1: none), predictions in `order` (default: as given), best IoU free GT."""
    I = iou(gt, pred)[0] if len(gt) and len(pred) else np.zeros((len(gt), len(pred)))
    m, taken = -np.ones(len(pred), int), np.zeros(len(gt), bool)
    for j in (range(len(pred)) if order is None else order):
        c = np.where((I[:, j] >= thr) & ~taken)[0]
        if len(c):
            i = c[np.argmax(I[c, j])]
            taken[i], m[j] = True, i
    return m


def gt_tracks(images, every):
    """GT hands linked across consecutive keyframes of a clip (same side when known; IoU >= 0.1 or centres within one box
    diagonal) -> {clip: [[(frame, box, hand), ...], ...]}."""
    by = {}
    for r in images:
        by.setdefault(r["clip"], []).append(r)
    out = {}
    for clip, rs in by.items():
        rs.sort(key=lambda r: r["frame"])
        tracks, live = [], []
        prev_f = None
        for r in rs:
            hs = [h for h in r["hands"] if h.get("det_status") != "ignore"]
            if prev_f is None or r["frame"] - prev_f != every:
                live = []
            nxt, used = [], set()
            pairs = []
            for a, tr in enumerate(live):
                pb = np.asarray(tr[-1][1], np.float64)
                for b, h in enumerate(hs):
                    hb = np.asarray(h["box"], np.float64)
                    if tr[-1][2]["is_right"] is not None and h["is_right"] is not None and tr[-1][2]["is_right"] != h["is_right"]:
                        continue
                    d = np.linalg.norm((pb[:2] + pb[2:]) / 2 - (hb[:2] + hb[2:]) / 2)
                    diag = 0.5 * (np.hypot(*(pb[2:] - pb[:2])) + np.hypot(*(hb[2:] - hb[:2])))
                    v = iou(pb, hb)[0][0, 0]
                    if v >= 0.1 or d < diag:
                        pairs.append((-v, d, a, b))
            for _, _, a, b in sorted(pairs):
                if a in used or any(b == x for _, x in nxt):
                    continue
                used.add(a)
                nxt.append((a, b))
            new_live = []
            for b, h in enumerate(hs):
                a = next((a for a, x in nxt if x == b), None)
                tr = live[a] if a is not None else []
                if a is None:
                    tracks.append(tr)
                tr.append((r["frame"], h["box"], h))
                new_live.append(tr)
            live, prev_f = new_live, r["frame"]
        out[clip] = tracks
    return out


def score_run(ann, run_dir, every, iou_thr=0.5, on_iou=0.3):
    from bench.det_eval import ok_mat

    images = ann["images"]
    runs = {}
    for r in images:
        if r["clip"] not in runs:
            p = os.path.join(run_dir, f"{r['clip']}.json")
            runs[r["clip"]] = {f["frame"]: f["hands"] for f in json.load(open(p))["frames"]} if os.path.exists(p) else None
    res = {}

    def add(name, k, v):
        res.setdefault(name, dict(gt=0, hit=0, hit_loose=0, pred=0, tp=0, tp_loose=0))[k] += v

    for r in images:
        P = runs[r["clip"]]
        if P is None:
            continue
        preds = sorted(P.get(r["frame"], []), key=lambda p: -p["score"])
        gts = [h for h in r["hands"] if h.get("det_status") != "ignore"]
        ign = [h["box"] for h in r["hands"] if h.get("det_status") == "ignore"]
        G, Pb = np.array([g["box"] for g in gts]).reshape(-1, 4), np.array([p["bbox"] for p in preds]).reshape(-1, 4)
        m = greedy(G, Pb, iou_thr)
        ok, I = ok_mat(G, Pb, iou_thr, True)
        ml, taken = -np.ones(len(preds), int), np.zeros(len(gts), bool)
        for j in range(len(preds)):
            c = np.where(ok[:, j] & ~taken)[0]
            if len(c):
                i = c[np.argmax(I[c, j])]
                taken[i], ml[j] = True, i
        if ign and preds:  # unmatched predictions mostly inside an ignored region are not false positives
            cov = iou(ign, Pb)[1].max(0)
            keep = (m >= 0) | (ml >= 0) | (cov < 0.5)
            preds, m, ml = [p for p, k in zip(preds, keep) if k], m[keep], ml[keep]
        view = r.get("tags", {}).get("view", "?")
        for i, g in enumerate(gts):
            for name in ("all", "view:" + view, "covering:" + g["tags"].get("covering", "?"), "clip:" + r["clip"]):
                add(name, "gt", 1)
                add(name, "hit", int(i in m))
                add(name, "hit_loose", int(i in ml))
        if r.get("fully_annotated"):
            for name in ("all", "view:" + view, "clip:" + r["clip"]):
                add(name, "pred", len(preds))
                add(name, "tp", int((m >= 0).sum()))
                add(name, "tp_loose", int((ml >= 0).sum()))
    out = {k: dict(gt=v["gt"], recall=v["hit"] / max(v["gt"], 1), recall_loose=v["hit_loose"] / max(v["gt"], 1),
                   precision=v["tp"] / max(v["pred"], 1) if v["pred"] else float("nan"),
                   precision_loose=v["tp_loose"] / max(v["pred"], 1) if v["pred"] else float("nan"), pred=v["pred"])
           for k, v in res.items()}
    # flicker / fragmentation on the dense frames between linked keyframes (GT box interpolated)
    fl = {}
    for clip, tracks in gt_tracks(images, every).items():
        P = runs.get(clip)
        if P is None:
            continue
        for tr in tracks:
            if len(tr) < 2:
                continue
            on, ids = [], set()
            cov = tr[0][2]["tags"].get("covering", "?")
            for k, ((f0, b0, _), (f1, b1, _)) in enumerate(zip(tr[:-1], tr[1:])):
                for f in range(f0, f1 + (k == len(tr) - 2)):
                    t = (f - f0) / (f1 - f0)
                    gb = (1 - t) * np.asarray(b0, np.float64) + t * np.asarray(b1, np.float64)
                    ps = P.get(f, [])
                    if not ps:
                        on.append(False)
                        continue
                    v = iou(gb, [p["bbox"] for p in ps])[0][0]
                    j = int(np.argmax(v))
                    on.append(bool(v[j] >= on_iou))
                    if on[-1] and ps[j].get("track_id") is not None:
                        ids.add(ps[j]["track_id"])
            on = np.array(on)
            sw = int(((on[:-1]) & (~on[1:])).sum())
            for name in ("all", "covering:" + cov, "clip:" + clip):
                d = fl.setdefault(name, dict(tracks=0, frames=0, on=0, off_switches=0, ids=0, segments=0))
                d["tracks"] += 1
                d["frames"] += len(on)
                d["on"] += int(on.sum())
                d["off_switches"] += sw
                d["ids"] += len(ids)
                d["segments"] += int(on[0]) + int(((~on[:-1]) & on[1:]).sum())
    for k, d in fl.items():
        o = out.setdefault(k, {})
        o.update(gt_tracks=d["tracks"], dense_frames=d["frames"], dense_recall=d["on"] / max(d["frames"], 1),
                 flicker_per_track=d["off_switches"] / max(d["tracks"], 1), flicker_per_100f=100 * d["off_switches"] / max(d["frames"], 1),
                 ids_per_track=d["ids"] / max(d["tracks"], 1), segments_per_track=d["segments"] / max(d["tracks"], 1))
    # temporal jitter of the output 3D wrist per output track (m / frame^2), and the share of non-finite world joints
    acc, nonfinite, nh = [], 0, 0
    for clip, P in runs.items():
        if P is None:
            continue
        seq = {}
        for f in sorted(P):
            for p in P[f]:
                nh += 1
                nonfinite += int(not p.get("finite", True))
                if p.get("track_id") is not None and p["src"] != "fill":
                    seq.setdefault(p["track_id"], []).append((f, np.asarray(p["wrist3d"], np.float64)))
        for s in seq.values():
            for (fa, a), (fb, b), (fc, c) in zip(s[:-2], s[1:-1], s[2:]):
                if fb - fa == 1 and fc - fb == 1:
                    acc.append(np.linalg.norm(a - 2 * b + c))
    out.setdefault("all", {}).update(wrist_acc_mm=1000 * float(np.median(acc)) if acc else float("nan"), out_hands=nh, nonfinite=nonfinite)
    return out


def small_view(ann, run_dir, iou_thr=0.5, small=16.0, near=0.5):
    """Reporting view for tiny hands (GT longer side < small px): recall at iou_thr, and the share of GT hands with an
    output hand whose 2D wrist lies within near x hand size of the GT box (a box-based wrist proxy: the internal GT has
    no wrist point). Per group: all / tool / bare."""
    runs, st = {}, {}
    for r in ann["images"]:
        if r["clip"] not in runs:
            p = os.path.join(run_dir, f"{r['clip']}.json")
            runs[r["clip"]] = {f["frame"]: f["hands"] for f in json.load(open(p))["frames"]} if os.path.exists(p) else None
        P = runs[r["clip"]]
        if P is None:
            continue
        preds = sorted(P.get(r["frame"], []), key=lambda p: -p["score"])
        gts = [h for h in r["hands"] if h.get("det_status") != "ignore"]
        m = greedy(np.array([g["box"] for g in gts]).reshape(-1, 4), np.array([p["bbox"] for p in preds]).reshape(-1, 4), iou_thr)
        for i, g in enumerate(gts):
            b = np.asarray(g["box"], np.float64)
            sz = max(b[2] - b[0], b[3] - b[1])
            if sz >= small:
                continue
            e = near * sz
            wn = any(b[0] - e <= p["wrist2d"][0] <= b[2] + e and b[1] - e <= p["wrist2d"][1] <= b[3] + e for p in preds)
            for name in ("all", "covering:" + g["tags"].get("covering", "?")):
                d = st.setdefault(name, [0, 0, 0])
                d[0] += 1
                d[1] += int(i in m)
                d[2] += int(wn)
    return {k: dict(gt=v[0], recall=v[1] / max(v[0], 1), wrist_near=v[2] / max(v[0], 1)) for k, v in st.items()}


def size_split(ann, min_px, keep_small=False):
    """--min_px: GT hands with a longer side < min_px become ignore regions (don't-care: neither a miss nor, when matched,
    a false positive). keep_small: the reverse (only those hands are scored), for the secondary small-hand recall."""
    small = lambda h: max(h["box"][2] - h["box"][0], h["box"][3] - h["box"][1]) < min_px
    def flip(h):
        if h.get("det_status") == "ignore" or small(h) != (not keep_small):
            return h
        return dict(h, det_status="ignore")
    return dict(ann, images=[dict(r, hands=[flip(h) for h in r["hands"]]) for r in ann["images"]])


def score(args):
    ann = json.load(open(os.path.join(args.root, "annotations.json")))
    full = ann
    if args.min_px > 0:
        ann = size_split(full, args.min_px)
    rows = {}
    for name in args.names.split(","):
        rows[name] = score_run(ann, os.path.join(args.root, "runs", name), args.every, args.iou)
        json.dump(rows[name], open(os.path.join(args.root, "runs", name, "metrics.json" if args.min_px <= 0 else f"metrics_min{args.min_px:g}.json"), "w"), indent=1)
    groups = sorted({g for r in rows.values() for g in r}, key=lambda g: (g != "all", g))
    cols = ["gt", "recall", "recall_loose", "precision", "precision_loose", "dense_recall", "flicker_per_100f", "flicker_per_track",
            "ids_per_track", "segments_per_track"]
    print(f"{'run':14s} {'group':26s} " + " ".join(f"{c[:11]:>11s}" for c in cols))
    for g in groups:
        for name, r in rows.items():
            v = r.get(g, {})
            print(f"{name:14s} {g:26s} " + " ".join(f"{v[c]:11.3f}" if isinstance(v.get(c), float) else f"{v.get(c, ''):>11}" for c in cols))
    for name, r in rows.items():
        a = r["all"]
        print(f"{name}: wrist acc (median) {a['wrist_acc_mm']:.2f} mm/f^2, output hands {a['out_hands']}, non-finite {a['nonfinite']}")
    for name in rows:  # secondary view: hands under 16 px
        sv = small_view(ann, os.path.join(args.root, "runs", name), args.iou)
        print(f"{name}: hands < 16 px: " + "  ".join(f"{k} n {v['gt']} recall {v['recall']:.3f} wrist-near {v['wrist_near']:.3f}" for k, v in sorted(sv.items())))
        if args.min_px > 0:  # secondary line: the don't-care hands under min_px
            sv = small_view(full, os.path.join(args.root, "runs", name), args.iou, small=args.min_px)
            print(f"{name}: hands < {args.min_px:g} px (don't-care, secondary): " + "  ".join(f"{k} n {v['gt']} recall {v['recall']:.3f}" for k, v in sorted(sv.items())))


def hot3d(args):
    """HOT3D-Clips as a bare-hand video set: clips.json (the tars of --clips, a bench split json) and annotations.json
    with GT on every --every-th rectified frame (box = projected visible MANO vertices; hands under half in view are
    ignore regions)."""
    from bench.datasets.hot3d import Hot3DClip

    split = json.load(open(args.clips))
    tars = [os.path.join(args.data_root, t) for t in split["clips"]["Aria"]]
    clips, images = [], []
    for t in tars:
        name = os.path.basename(t)[:-4]
        clip = Hot3DClip(t, os.environ["MANO_DIR"])
        clips.append(dict(name=name, video=t, start=0, n=len(clip), view="ego"))
        for i in range(0, len(clip), args.every):
            f = clip.frame(i)
            hands = [dict(box=[round(float(x), 1) for x in h["bbox"]], is_right=bool(h["is_right"]), tags=dict(covering="bare", view="ego"))
                     for h in f["hands"]]
            hands += [dict(box=[round(float(x), 1) for x in h["bbox"]], is_right=None, tags={}, det_status="ignore") for h in f["ignore"]]
            key = f"{name}/{i:05d}.jpg"
            images.append(dict(id=key, file=key, subset=name, clip=name, frame=i, hw=list(f["image"].shape[:2]), fully_annotated=True,
                               tags=dict(view="ego"), hands=hands))
        print(name, len(clip), "frames", flush=True)
    os.makedirs(args.root, exist_ok=True)
    json.dump(clips, open(os.path.join(args.root, "clips.json"), "w"), indent=1)
    json.dump(dict(images=images), open(os.path.join(args.root, "annotations.json"), "w"))
    n = sum(1 for r in images for h in r["hands"] if h.get("det_status") != "ignore")
    print(len(clips), "clips,", len(images), "keyframes,", n, "hands")


def dets(args):
    """Image mode on a bench2d-format set (--ann, --img_root) with --method_args: the kept hands in the bench.det_eval
    --dets format (+ the mean model-call time)."""
    import fah

    over = json.loads(args.method_args)
    model = fah.load(args.model, mode="image", mesh=args.mesh, **({"weights": args.weights} if args.weights else {}), **over)
    out, sec = {}, 0.0
    for r in json.load(open(args.ann))["images"]:
        img = cv2.imread(os.path.join(args.img_root, r["file"]))
        if img is None:
            continue
        t0 = time.perf_counter()
        hs = model(img)
        sec += time.perf_counter() - t0
        out[r["id"]] = dict(boxes=[np.round(np.asarray(h["bbox"], np.float64), 1).tolist() for h in hs],
                            scores=[round(float(h["score"]), 4) for h in hs], right=[bool(h["is_right"]) for h in hs])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print(len(out), "images ->", args.out, f"{1000 * sec / max(len(out), 1):.1f} ms/image (model call)")


def units(ann, run_dir, every, iou_thr=0.5, on_iou=0.3, loose=False):
    """Per-keyframe and per-GT-track records of a run for paired bootstrap: keyframes (GT hands' covering / hit, each
    scored prediction's covering (matched GT, else the nearest GT hand by centre) / TP), GT tracks (covering, view,
    dense on/off, off switches, wrist 3D accelerations of the matched output track)."""
    images, runs = ann["images"], {}
    for r in images:
        if r["clip"] not in runs:
            p = os.path.join(run_dir, f"{r['clip']}.json")
            runs[r["clip"]] = {f["frame"]: f["hands"] for f in json.load(open(p))["frames"]} if os.path.exists(p) else None
    kf = []
    for r in images:
        P = runs[r["clip"]]
        if P is None:
            continue
        preds = sorted(P.get(r["frame"], []), key=lambda p: -p["score"])
        gts = [h for h in r["hands"] if h.get("det_status") != "ignore"]
        ign = [h["box"] for h in r["hands"] if h.get("det_status") == "ignore"]
        G, Pb = np.array([g["box"] for g in gts]).reshape(-1, 4), np.array([p["bbox"] for p in preds]).reshape(-1, 4)
        m = greedy(G, Pb, iou_thr)
        if loose:
            from bench.det_eval import ok_mat

            ok, I = ok_mat(G, Pb, iou_thr, True)
            m, taken = -np.ones(len(Pb), int), np.zeros(len(gts), bool)
            for j in range(len(Pb)):
                c = np.where(ok[:, j] & ~taken)[0]
                if len(c):
                    i = c[np.argmax(I[c, j])]
                    taken[i], m[j] = True, i
        if ign and preds:
            keep = (m >= 0) | (iou(ign, Pb)[1].max(0) < 0.5)
            Pb, m = Pb[keep], m[keep]
        cov = [("covering:" + g["tags"].get("covering", "?"), "who:" + g["tags"].get("who", "?")) for g in gts]  # group labels
        pc = []
        for j in range(len(Pb)):
            if m[j] >= 0:
                pc.append(cov[m[j]])
            elif gts:
                c = (Pb[j, :2] + Pb[j, 2:]) / 2
                pc.append(cov[int(np.argmin(np.linalg.norm((G[:, :2] + G[:, 2:]) / 2 - c, axis=1)))])
            else:
                pc.append(("none",))
        kf.append(dict(clip=r["clip"], view=r.get("tags", {}).get("view", "?"), fa=bool(r.get("fully_annotated")), gt=[(c, int(i in m)) for i, c in enumerate(cov)],
                       pred=[(c, int(k >= 0)) for c, k in zip(pc, m)]))
    tr_out = []
    view = {r["clip"]: r.get("tags", {}).get("view", "?") for r in images}
    for clip, tracks in gt_tracks(images, every).items():
        P = runs.get(clip)
        if P is None:
            continue
        for tr in tracks:
            if len(tr) < 2:
                continue
            on, hit = [], {}
            for k, ((f0, b0, _), (f1, b1, _)) in enumerate(zip(tr[:-1], tr[1:])):
                for f in range(f0, f1 + (k == len(tr) - 2)):
                    t = (f - f0) / (f1 - f0)
                    gb = (1 - t) * np.asarray(b0, np.float64) + t * np.asarray(b1, np.float64)
                    ps = P.get(f, [])
                    v = iou(gb, [p["bbox"] for p in ps])[0][0] if ps else np.zeros(0)
                    j = int(np.argmax(v)) if len(v) else -1
                    on.append(bool(j >= 0 and v[j] >= on_iou))
                    if on[-1] and ps[j].get("track_id") is not None and ps[j]["src"] != "fill":
                        hit[f] = (ps[j]["track_id"], np.asarray(ps[j]["wrist3d"], np.float64))
            on = np.array(on)
            acc = [float(np.linalg.norm(hit[f][1] - 2 * hit[f + 1][1] + hit[f + 2][1])) for f in sorted(hit)
                   if f + 1 in hit and f + 2 in hit and hit[f][0] == hit[f + 1][0] == hit[f + 2][0]]
            tags0 = tr[0][2]["tags"]
            tr_out.append(dict(clip=clip, covering=("covering:" + tags0.get("covering", "?"), "who:" + tags0.get("who", "?")), view=view[clip],
                               frames=len(on), on=int(on.sum()),
                               sw=int((on[:-1] & ~on[1:]).sum()), acc=acc))
    return kf, tr_out


def metrics(kf, trs, group):
    sel_g = lambda c, v, cl: group == "all" or group in c or group == "view:" + v or group == "clip:" + cl  # c: the hand's labels
    gt = [h for k in kf for h in k["gt"] if sel_g(h[0], k["view"], k["clip"])]
    pr = [p for k in kf if k["fa"] for p in k["pred"] if sel_g(p[0], k["view"], k["clip"])]
    ts = [t for t in trs if sel_g(t["covering"], t["view"], t["clip"])]
    fr = sum(t["frames"] for t in ts)
    acc = [a for t in ts for a in t["acc"]]
    return dict(recall=np.mean([h[1] for h in gt]) if gt else np.nan, precision=np.mean([p[1] for p in pr]) if pr else np.nan,
                dense_recall=sum(t["on"] for t in ts) / max(fr, 1), flicker_per_100f=100 * sum(t["sw"] for t in ts) / max(fr, 1),
                jitter_mm=1000 * float(np.median(acc)) if acc else np.nan)


def compare(args):
    """Paired bootstrap (--boot resamples of keyframes and of GT tracks, the same for both runs) of run b - run a."""
    ann = json.load(open(os.path.join(args.root, "annotations.json")))
    a, b = args.names.split(",")[:2]
    have = lambda n, c: os.path.exists(os.path.join(args.root, "runs", n, c + ".json"))
    keep = {c for c in {r["clip"] for r in ann["images"]} if have(a, c) and have(b, c) and (not args.clips or c in args.clips.split(","))}
    ann = dict(ann, images=[r for r in ann["images"] if r["clip"] in keep])  # the clips both runs (and --clips) cover
    full = ann
    if args.min_px > 0:
        ann = size_split(full, args.min_px)
    ka, ta = units(ann, os.path.join(args.root, "runs", a), args.every, args.iou, loose=args.loose)
    kb, tb = units(ann, os.path.join(args.root, "runs", b), args.every, args.iou, loose=args.loose)
    assert len(ka) == len(kb) and len(ta) == len(tb), "runs cover different clips"
    rng = np.random.default_rng(0)
    groups = ["all", "covering:bare", "covering:tool", "view:third", "view:wrist"] + [g for g in args.groups.split(",") if g]
    names = ["recall", "precision", "dense_recall", "flicker_per_100f", "jitter_mm"]
    out = {}
    print(f"{a} -> {b}: difference (b - a) [95% paired bootstrap CI, {args.boot} resamples of {len(ka)} keyframes / {len(ta)} GT tracks]")
    for g in groups:
        ma, mb = metrics(ka, ta, g), metrics(kb, tb, g)
        boot = {k: [] for k in names}
        for _ in range(args.boot):
            ik, it = rng.integers(0, len(ka), len(ka)), rng.integers(0, len(ta), len(ta))
            xa = metrics([ka[i] for i in ik], [ta[i] for i in it], g)
            xb = metrics([kb[i] for i in ik], [tb[i] for i in it], g)
            for k in names:
                boot[k].append(xb[k] - xa[k])
        out[g] = {k: dict(a=ma[k], b=mb[k], diff=mb[k] - ma[k], ci=[float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5))])
                  for k in names}
        print(f"  {g:15s} " + "  ".join(f"{k} {ma[k]:.3f}->{mb[k]:.3f} [{out[g][k]['ci'][0]:+.3f},{out[g][k]['ci'][1]:+.3f}]" for k in names))
    if args.min_px > 0:  # secondary line: recall of the don't-care hands under min_px (same keyframe resamples)
        sa = units(size_split(full, args.min_px, True), os.path.join(args.root, "runs", a), args.every, args.iou)[0]
        sb = units(size_split(full, args.min_px, True), os.path.join(args.root, "runs", b), args.every, args.iou)[0]
        rng = np.random.default_rng(0)
        for g in groups[:3]:
            ma, mb = metrics(sa, [], g)["recall"], metrics(sb, [], g)["recall"]
            bt = []
            for _ in range(args.boot):
                ik = rng.integers(0, len(sa), len(sa))
                bt.append(metrics([sb[i] for i in ik], [], g)["recall"] - metrics([sa[i] for i in ik], [], g)["recall"])
            n = sum(1 for k in sa for h in k["gt"] if g == "all" or g in h[0])
            ci = [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))] if n else [np.nan, np.nan]
            out[f"small<{args.min_px:g}:{g}"] = dict(recall=dict(a=ma, b=mb, diff=mb - ma, ci=ci), n=n)
            print(f"  small<{args.min_px:g} {g:15s} (secondary, n {n}) recall {ma:.3f}->{mb:.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    json.dump(out, open(os.path.join(args.root, "runs", b, f"compare_{a}" + ("" if args.min_px <= 0 else f"_min{args.min_px:g}") + ("_loose" if args.loose else "") + ".json"), "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["extract", "sheets", "assemble", "run", "score", "compare", "hot3d", "dets"])
    p.add_argument("--root", default="")
    p.add_argument("--clips", default="", help="extract: clips.json; run: comma-separated clip names (default all)")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--decisions", default="")
    p.add_argument("--name", default="base")
    p.add_argument("--names", default="base")
    p.add_argument("--model", default="fah")
    p.add_argument("--mode", default="video", choices=["video", "world", "image"])
    p.add_argument("--mesh", default="none")
    p.add_argument("--weights", default="")
    p.add_argument("--method_args", default="{}")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--loose", action="store_true", help="compare: also accept centre-inside + both coverages >= 0.5 matches (bench.det_eval loose)")
    p.add_argument("--save_j3d", action="store_true", help="run: also save the 21 3D joints (camera frame; world frame in world mode)")
    p.add_argument("--min_px", type=float, default=0.0, help="score / compare: GT hands with a longer side under this are don't-care (ignore regions); a secondary line reports their recall")
    p.add_argument("--per_sheet", type=int, default=4)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--groups", default="", help="compare: extra groups (covering:<c>, who:<w>, view:<v>, clip:<name>), comma-separated")
    p.add_argument("--data_root", default="", help="hot3d: the HOT3D-Clips root (train_aria/...)")
    p.add_argument("--ann", default="", help="dets: bench2d annotations.json")
    p.add_argument("--img_root", default="", help="dets: its image root")
    p.add_argument("--out", default="", help="dets: output json")
    args = p.parse_args()
    {"extract": extract, "sheets": zoom_sheets, "assemble": assemble, "run": run, "score": score, "compare": compare, "hot3d": hot3d, "dets": dets}[args.cmd](args)
