"""Post-hoc depth variants of far third-person runs (bench.far3p): each variant rewrites the matched-format run pickles
with new camera-frame joints (the root moved along its viewing ray, so the 2D projection stays) and is scored with
bench.far3p score / compare like any run. Diagnostics use GT (oracle_*), the rest only the run's own outputs or
cached per-frame context (bench.far3p_fix cache: body keypoints, metric depth).

    python -m bench.far3p_fix diag --root $F --name off [--scales 2]
    python -m bench.far3p_fix cache --root $F --name off --depth depthpro|moge2 [--body] [--scales 2,3]
    python -m bench.far3p_fix apply --root $F --name off --variant kf [--args '{"c": 1.5}'] [--cache off_depthpro]
    python -m bench.far3p_fix bf --hot3d $DATA/hot3d --bench2d $NBH/data_root/bench2d_cc --far3p $F --out bf.json
    python -m bench.far3p_fix fab --root $F --scales 2,3,4      # FAB-L (the user's body model; PYTHONPATH = FAB repo) per clip
    python -m bench.far3p_fix apply --root $F --name vc0.25 --variant fabtrk --fab fab [--args '{"win": 30}']
variants: geo (translation refit of the predicted root-relative joints to the predicted 2D joints), kf (per-track causal
constant-velocity Kalman filter in depth, measurement SD = z x c / hand size px), oracle_z (GT root depth),
oracle_trk (one GT-fitted depth factor per output track); with a cache: dmap (root depth = median metric depth at the
hand's 2D joints), dtrk (per-track causal scale: FAH depth x running median of dmap / FAH depth over the track so far),
btrk (the same with the depth at the body pose's nearest wrist keypoint), fabmod (fah.fab_anchor.FABAnchor on the stored
hands with the cached FAB people; --args = its keyword arguments), fabtrk (the same scale from FAB-L's metric
wrists: k = median of z_FAB / z_FAH over the track's last --args win frames, the FAH root moved along its own ray; FAB's
wrist of the hand's side nearest to FAH's 2D wrist, within 2 hand sizes; --args every N: FAB only on every N-th frame,
mode "hold": the last FAB wrist depth instead of the ratio).
cache: per frame, for every output hand of the run, the metric depth (the clip's K as focal) sampled at its 21 2D
joints and the median in its box, and (--body, fah.body.BodyPose) the persons' COCO-17 keypoints with the depth there.
Depth models: depthpro (transformers apple/DepthPro-hf, Apple ML research licence), moge2 (Ruicheng/moge-2-vitl-normal,
the FAH world camera's metric depth; needs the moge package).
"""
import argparse
import glob
import json
import os
import pickle
from collections import defaultdict

import numpy as np

from bench.common import box_iou, match_hands
from bench.far3p import box_size


def move_root(p, z):
    j = np.asarray(p["joints3d"], np.float64)
    r = j[0] * (z / j[0, 2])
    return dict(p, joints3d=(j - j[0] + r).astype(np.float32))


def geo_z(p, K):
    j = np.asarray(p["joints3d"], np.float64)
    uv = np.asarray(p["joints2d"], np.float64)
    rel = j - j[0]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = uv[:, 0] - cx, uv[:, 1] - cy
    n = len(rel)
    M = np.zeros((2 * n, 3))
    M[:n, 0], M[:n, 2] = fx, -u
    M[n:, 1], M[n:, 2] = fy, -v
    b = np.concatenate([u * rel[:, 2] - fx * rel[:, 0], v * rel[:, 2] - fy * rel[:, 1]])
    t = np.linalg.lstsq(M, b, rcond=None)[0]
    return float(t[2]) if t[2] > 0.05 else float(j[0, 2])


def hand_px(p):
    b = np.asarray(p["bbox"], np.float64)
    return max(b[2] - b[0], b[3] - b[1], 1.0)


def kalman(seq, c=1.5, acc=2.0, fps=30.0):
    dt = 1 / fps
    F = np.array([[1, dt], [0, 1]])
    Q = acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    out, x, P, last = [], None, None, None
    for t, z, px in seq:
        R = (z * c / px) ** 2
        if x is None or t - last > 15:
            x, P = np.array([z, 0.0]), np.diag([R, 1.0])
        else:
            for _ in range(t - last):
                x, P = F @ x, F @ P @ F.T + Q
            S = P[0, 0] + R
            k = P[:, 0] / S
            x = x + k * (z - x[0])
            P = P - np.outer(k, P[0])
        last = t
        out.append(float(x[0]))
    return out


def depth_model(name, dev):
    import torch

    if name == "depthpro":
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast

        proc = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
        net = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", torch_dtype=torch.float16).to(dev).eval()

        @torch.no_grad()
        def run(img, K):
            inp = proc(images=np.ascontiguousarray(img[..., ::-1]), return_tensors="pt").to(dev)
            raw = net(pixel_values=inp["pixel_values"].half()).predicted_depth.float()
            raw = torch.nn.functional.interpolate(raw[:, None], size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            return (float(K[0, 0]) / (raw.clamp(min=1e-4) * img.shape[1])).clamp(0.05, 200).cpu().numpy()
        return run
    from moge.model.v2 import MoGeModel

    net = MoGeModel.from_pretrained(os.environ.get("MOGE_CKPT", "Ruicheng/moge-2-vitl-normal")).to(dev).eval()

    @torch.no_grad()
    def run(img, K):
        x = torch.tensor(img[..., ::-1] / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)
        fov = float(np.degrees(2 * np.arctan(img.shape[1] / 2 / K[0, 0])))
        d = net.infer(x, fov_x=fov, use_fp16=dev != "cpu", apply_mask=False)["depth"]
        return torch.nan_to_num(d, nan=0.0, posinf=0.0).cpu().numpy()
    return run


def sample(D, uv):
    import cv2

    uv = np.asarray(uv, np.float32).reshape(-1, 1, 2)
    v = cv2.remap(D.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return v.reshape(-1)


def cache(a):
    import cv2

    dev = "cuda"
    depth = depth_model(a.depth, dev)
    body = None
    if a.body:
        from fah.body import BodyPose

        body = BodyPose(dev)
    od = os.path.join(a.root, "cache", f"{a.name}_{a.depth}")
    os.makedirs(od, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(a.root, "runs", a.name, "*.pkl"))):
        out = os.path.join(od, os.path.basename(path))
        if os.path.exists(out):
            continue
        c = pickle.load(open(path, "rb"))
        if a.scales and c["scale"] not in a.scales:
            continue
        cd = os.path.join(a.root, "clips", c["clip"])
        res = []
        for fr in c["frames"]:
            img = cv2.imread(os.path.join(cd, f"{fr['index']:05d}.jpg"))
            D = depth(img, fr["K"])
            hands = []
            for p in fr["pred"]:
                b = np.clip(np.asarray(p["bbox"], np.float64), 0, [img.shape[1] - 1, img.shape[0] - 1] * 2).astype(int)
                hands.append(dict(d21=sample(D, p["joints2d"]).astype(np.float32),
                                  dbox=float(np.median(D[b[1]:b[3] + 1, b[0]:b[2] + 1])) if b[3] >= b[1] and b[2] >= b[0] else np.nan))
            persons = []
            if body is not None:
                for q in body(img):
                    persons.append(dict(box=q["box"], kps=q["kps"].astype(np.float32), conf=q["conf"].astype(np.float32),
                                        dk=sample(D, q["kps"]).astype(np.float32)))
            res.append(dict(index=fr["index"], hands=hands, persons=persons))
        with open(out + ".tmp", "wb") as f:
            pickle.dump(dict(clip=c["clip"], depth=a.depth, frames=res), f)
        os.replace(out + ".tmp", out)
        print("cached", c["clip"], len(res), flush=True)


def bf(a):
    import cv2
    import fah
    from fah.estimator import default_cam_int

    model = fah.load("fah", mode="image", mesh="none")
    est = model.method.est
    make, vals = est._make_batch, []

    def hook(crops):
        b = make(crops)
        vals.extend((b["bbox_scale"][:, 0, 0].float() / b["cam_int"][:, 0, 0].float()).cpu().tolist())
        return b
    est._make_batch = hook
    srcs = []
    if a.hot3d:
        from bench.datasets.hot3d import Hot3DClip

        def gen_hot3d():
            for t in sorted(glob.glob(os.path.join(a.hot3d, "**", "*.tar"), recursive=True)):
                clip = Hot3DClip(t, os.environ.get("MANO_DIR", "data/mano"))
                for i in range(0, len(clip), a.every):
                    fr = clip.frame(i)
                    yield fr["image"], fr["K"], fr["hands"]
        srcs.append(("hot3d", gen_hot3d))
    if a.bench2d:
        from bench.bench2d.dataset import Bench2D

        def gen_b2d(sub):
            for _, ch in Bench2D(a.bench2d, subsets=[sub]).chunks(100):
                for i in range(0, len(ch), max(a.every // 5, 1)):
                    fr = ch.frame(i)
                    yield fr["image"], fr["K"], fr["hands"]
        for sub in sorted({r["subset"] for r in json.load(open(os.path.join(a.bench2d, "annotations.json")))["images"]}):
            srcs.append((f"bench2d:{sub}", lambda sub=sub: gen_b2d(sub)))
    if a.far3p:
        def gen_far(f):
            for d in sorted(glob.glob(os.path.join(a.far3p, "clips", f"*_s{f:g}"))):
                g = pickle.load(open(os.path.join(d, "gt.pkl"), "rb"))
                for fr in g["frames"][::a.every * 3]:
                    yield cv2.imread(os.path.join(d, f"{fr['index']:05d}.jpg")), g["K"], fr["hands"]
        srcs.append(("panoptic_x1", lambda: gen_far(1.0)))
    out = {}
    for name, gen in srcs:
        vals.clear()
        for img, K, hands in gen():
            if not hands:
                continue
            K = np.asarray(K if K is not None else default_cam_int(*img.shape[:2]), np.float32)
            est.process_image(img, boxes=np.array([h["bbox"] for h in hands], np.float32), is_right=np.array([h["is_right"] for h in hands]),
                              cam_int=K)
        v = np.asarray(vals)
        out[name] = dict(n=len(v), pct={q: float(np.percentile(v, q)) for q in (1, 2, 5, 10, 25, 50)} if len(v) else {})
        print(name, out[name], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


def fab_compact(q, hw):
    vis = q.get("keypoint_visibility")
    return dict(box=np.asarray(q["box"], np.float32), hw=tuple(int(v) for v in hw),
                w3d={True: np.asarray(q["keypoints3d"][41], np.float32), False: np.asarray(q["keypoints3d"][62], np.float32)},
                w2d={True: np.asarray(q["keypoints2d"][41], np.float32), False: np.asarray(q["keypoints2d"][62], np.float32)},
                torso2d=np.asarray(q["keypoints2d"][[5, 6, 9, 10]], np.float32),
                torso_out=None if vis is None else np.asarray(vis)[[5, 6, 9, 10], 2].astype(np.float32),
                keypoints2d=np.asarray(q["keypoints2d"], np.float16), keypoint_visibility=None if vis is None else np.asarray(vis, np.float16))


def fab_run(a):
    import cv2
    from fab.predictor import FABPredictor

    fab = FABPredictor(a.fab_model, fast=False, bm_dir="/nonexistent_body_models", smpl_fitter="")
    od = os.path.join(a.root, a.out_name)
    os.makedirs(od, exist_ok=True)
    if a.hot3d_split or a.videos:
        from types import SimpleNamespace

        from bench.far3p import sources

        for name, meta, gen in sources(SimpleNamespace(hot3d_split=a.hot3d_split, hot3d_root=a.hot3d_root, videos=a.videos, root=a.root)):
            out = os.path.join(od, name + ".pkl")
            if os.path.exists(out):
                continue
            items = list(gen())
            res = []
            for (img, K, fr), people in zip(items, fab.predict_video([im[..., ::-1].copy() for im, _, _ in items],
                                                                      K=None if items[0][1] is None else np.asarray(items[0][1], np.float64))):
                res.append(dict(index=fr["index"], people=[fab_compact(q, img.shape[:2])
                                                         for q in people]))
            with open(out + ".tmp", "wb") as f:
                pickle.dump(dict(clip=name, model=a.fab_model, frames=res), f)
            os.replace(out + ".tmp", out)
            print("fab", name, len(res), sum(len(r["people"]) > 0 for r in res), "frames with a person", flush=True)
        return
    for d in sorted(glob.glob(os.path.join(a.root, "clips", "*"))):
        g = pickle.load(open(os.path.join(d, "gt.pkl"), "rb"))
        if a.scales and g["scale"] not in a.scales:
            continue
        out = os.path.join(od, g["clip"] + ".pkl")
        if os.path.exists(out):
            continue
        frames = [cv2.imread(os.path.join(d, f"{fr['index']:05d}.jpg"))[..., ::-1].copy() for fr in g["frames"]]
        res = []
        for fr, people in zip(g["frames"], fab.predict_video(frames, K=np.asarray(g["K"], np.float64))):
            res.append(dict(index=fr["index"], people=[fab_compact(q, g['size'])
                                                     for q in people]))
        with open(out + ".tmp", "wb") as f:
            pickle.dump(dict(clip=g["clip"], model=a.fab_model, frames=res), f)
        os.replace(out + ".tmp", out)
        print("fab", g["clip"], len(res), flush=True)


def fab_wrist(p, people):
    w = np.asarray(p["joints2d"], np.float64)[0]
    best, bd = None, 2 * hand_px(p)
    for q in people:
        d = np.linalg.norm(q["w2d"][bool(p["is_right"])] - w)
        if d < bd:
            best, bd = float(q["w3d"][bool(p["is_right"])][2]), d
    return best


def body_wrist(p, persons, kp_thresh=0.3):
    best, bd = None, np.inf
    w = np.asarray(p["joints2d"], np.float64)[0]
    size = hand_px(p)
    for q in persons:
        for k in (9, 10):
            if q["conf"][k] < kp_thresh:
                continue
            d = np.linalg.norm(q["kps"][k] - w)
            if d < bd and d < 2 * size:
                best, bd = float(q["dk"][k]), d
    return best


def track_scale(items, ratio, win=0):
    out, hist = [], []
    for r in ratio:
        if r is not None and np.isfinite(r) and r > 0:
            hist.append(np.log(r))
        h = hist[-win:] if win else hist
        out.append(float(np.exp(np.median(h))) if h else 1.0)
    return out


def variant_clip(c, name, args, cc=None):
    frames = c["frames"]
    if name == "fabmod":
        from fah.fab_anchor import FABAnchor

        anc = FABAnchor([f["people"] for f in cc["frames"]], **args)
        for t, fr in enumerate(frames):
            anc.anchor(fr["pred"], fr["K"], t, hw=fr.get("image_size"))
        c["fab_anchor_stats"] = anc.stats
        return c
    if name == "dmap":
        for fr, cf in zip(frames, cc["frames"]):
            fr["pred"] = [move_root(p, float(np.median(h["d21"]))) if np.isfinite(p["joints3d"]).all() and np.median(h["d21"]) > 0.05 else p
                          for p, h in zip(fr["pred"], cf["hands"])]
        return c
    if name == "geo":
        for fr in frames:
            fr["pred"] = [move_root(p, geo_z(p, fr["K"])) if np.isfinite(p["joints3d"]).all() else p for p in fr["pred"]]
        return c
    if name == "oracle_z":
        for fr in frames:
            m, _ = match_hands(fr["pred"], fr["gt"])
            for gi, pi in m:
                if pi is not None:
                    fr["pred"][pi] = move_root(fr["pred"][pi], float(fr["gt"][gi]["joints3d"][0][2]))
        return c
    tracks = defaultdict(list)
    for fi, fr in enumerate(frames):
        for pi, p in enumerate(fr["pred"]):
            if np.isfinite(p["joints3d"]).all():
                tracks[p.get("track_id", -1 - pi)].append((fi, pi))
    if name == "oracle_trk":
        for tid, items in tracks.items():
            r = []
            for fi, pi in items:
                fr = frames[fi]
                m, _ = match_hands(fr["pred"], fr["gt"])
                g = [gi for gi, q in m if q == pi]
                if g:
                    r.append(fr["gt"][g[0]]["joints3d"][0][2] / fr["pred"][pi]["joints3d"][0][2])
            k = float(np.median(r)) if r else 1.0
            for fi, pi in items:
                p = frames[fi]["pred"][pi]
                frames[fi]["pred"][pi] = move_root(p, p["joints3d"][0][2] * k)
        return c
    if name in ("dtrk", "btrk", "fabtrk"):
        for tid, items in tracks.items():
            ratio = []
            for fi, pi in items:
                z = float(frames[fi]["pred"][pi]["joints3d"][0][2])
                if name == "dtrk":
                    d = float(np.median(cc["frames"][fi]["hands"][pi]["d21"]))
                elif name == "fabtrk":
                    d = fab_wrist(frames[fi]["pred"][pi], cc["frames"][fi]["people"])
                else:
                    d = body_wrist(frames[fi]["pred"][pi], cc["frames"][fi]["persons"])
                ok = d is not None and d > 0.05 and frames[fi]["index"] % args.get("every", 1) == 0
                ratio.append(d / z if ok else None)
            if args.get("mode") == "hold":
                last = None
                for (fi, pi), r in zip(items, ratio):
                    p = frames[fi]["pred"][pi]
                    if r is not None:
                        last = r * float(p["joints3d"][0][2])
                    if last is not None:
                        frames[fi]["pred"][pi] = move_root(p, last)
                continue
            ks = track_scale(items, ratio, args.get("win", 0))
            for (fi, pi), k in zip(items, ks):
                p = frames[fi]["pred"][pi]
                frames[fi]["pred"][pi] = move_root(p, float(p["joints3d"][0][2]) * k)
        return c
    if name == "kf":
        for tid, items in tracks.items():
            seq = [(fi, float(frames[fi]["pred"][pi]["joints3d"][0][2]), hand_px(frames[fi]["pred"][pi])) for fi, pi in items]
            zs = kalman(seq, **args)
            for (fi, pi), z in zip(items, zs):
                frames[fi]["pred"][pi] = move_root(frames[fi]["pred"][pi], z)
        return c
    raise ValueError(name)


def apply(a):
    src = os.path.join(a.root, "runs", a.name)
    tag = a.tag or a.variant
    dst = os.path.join(a.root, "runs", f"{a.name}~{tag}")
    os.makedirs(dst, exist_ok=True)
    args = json.loads(a.args)
    for path in sorted(glob.glob(os.path.join(src, "*.pkl"))):
        c = pickle.load(open(path, "rb"))
        if a.scales and c["scale"] not in a.scales:
            continue
        cc = None
        if a.fab:
            cp = os.path.join(a.root, a.fab, os.path.basename(path))
            if not os.path.exists(cp):
                continue
            cc = pickle.load(open(cp, "rb"))
        elif a.cache:
            cp = os.path.join(a.root, "cache", a.cache, os.path.basename(path))
            if not os.path.exists(cp):
                continue
            cc = pickle.load(open(cp, "rb"))
        c = variant_clip(c, a.variant, args, cc)
        with open(os.path.join(dst, os.path.basename(path)), "wb") as f:
            pickle.dump(c, f)
    json.dump(dict(src=a.name, variant=a.variant, args=args), open(os.path.join(dst, "args.json"), "w"))
    print("wrote", dst)


def diag(a):
    rows = []
    for path in sorted(glob.glob(os.path.join(a.run_dir or os.path.join(a.root, "runs", a.name), "*.pkl"))):
        c = pickle.load(open(path, "rb"))
        c.setdefault("scale", 1.0)
        if a.scales and c["scale"] not in a.scales:
            continue
        for fr in c["frames"]:
            m, _ = match_hands(fr["pred"], fr["gt"])
            for gi, pi in m:
                if pi is None:
                    continue
                p, g = fr["pred"][pi], fr["gt"][gi]
                if not np.isfinite(p["joints3d"]).all():
                    continue
                gb, pb = np.asarray(g["bbox"], np.float64), np.asarray(p["bbox"], np.float64)
                pj, gj = np.asarray(p["joints3d"], np.float64), np.asarray(g["joints3d"], np.float64)
                uvp, uvg = np.asarray(p["joints2d"], np.float64), np.asarray(g["joints2d"], np.float64)
                ext = lambda uv: np.ptp(uv, axis=0).max()
                bone = lambda j: np.linalg.norm(j[[0, 0, 0, 0]] - j[[5, 9, 13, 17]], axis=1).mean()
                rows.append(dict(scale=c["scale"], size=box_size(g), rel_dz=pj[0, 2] / gj[0, 2] - 1, z=gj[0, 2],
                                 box_ratio=max(np.ptp(pb[[0, 2]]), np.ptp(pb[[1, 3]])) / max(np.ptp(gb[[0, 2]]), np.ptp(gb[[1, 3]])),
                                 kp_ratio=ext(uvp) / max(ext(uvg), 1e-6), bone_ratio=bone(pj) / bone(gj),
                                 geo=geo_z(p, fr["K"]) / gj[0, 2] - 1, iou=box_iou(pb, gb),
                                 w2d=np.linalg.norm(uvp[0] - uvg[0]) / box_size(g), tz_net=float(p["cam_t"][2]) / gj[0, 2] - 1 if "cam_t" in p else np.nan))
    keys = ("rel_dz", "tz_net", "geo", "box_ratio", "kp_ratio", "bone_ratio", "iou", "w2d")
    print(f"| scale | n | size | " + " | ".join(f"{k} med [q25, q75]" for k in keys) + " | corr(rel_dz, log box_ratio) | corr(rel_dz, log bone) |")
    print("|" + "---|" * (len(keys) + 5))
    for s in sorted({r["scale"] for r in rows}):
        R = [r for r in rows if r["scale"] == s]
        q = lambda k: np.nanpercentile([r[k] for r in R], [50, 25, 75])
        cc = lambda k: np.corrcoef([r["rel_dz"] for r in R], np.log([r[k] for r in R]))[0, 1]
        print(f"| {s:g} | {len(R)} | {np.median([r['size'] for r in R]):.1f} | " + " | ".join("{:.3f} [{:.3f}, {:.3f}]".format(*q(k)) for k in keys)
              + f" | {cc('box_ratio'):.2f} | {cc('bone_ratio'):.2f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("--root", default="")
    d.add_argument("--name", default="")
    d.add_argument("--run_dir", default="", help="any bench.run-format run directory instead of <root>/runs/<name>")
    d.add_argument("--scales", default="")
    r = sub.add_parser("apply")
    r.add_argument("--root", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--variant", required=True)
    r.add_argument("--args", default="{}")
    r.add_argument("--tag", default="")
    r.add_argument("--scales", default="")
    r.add_argument("--cache", default="")
    r.add_argument("--fab", default="", help="FAB outputs dir under --root (bench.far3p_fix fab), for fabtrk")
    q = sub.add_parser("bf", help="crop size / focal of GT-box crops (the training crop rule) per source")
    q.add_argument("--hot3d", default="")
    q.add_argument("--bench2d", default="")
    q.add_argument("--far3p", default="")
    q.add_argument("--every", type=int, default=10)
    q.add_argument("--out", required=True)
    q.add_argument("--scales", default="")
    fb = sub.add_parser("fab", help="FAB-L video mode on every clip (camera-frame MHR70 wrists per person)")
    fb.add_argument("--root", required=True)
    fb.add_argument("--scales", default="")
    fb.add_argument("--fab_model", default="fab-l")
    fb.add_argument("--out_name", default="fab", help="cache dir under --root")
    fb.add_argument("--hot3d_split", default="")
    fb.add_argument("--hot3d_root", default="")
    fb.add_argument("--videos", default="", help="a bench.video_recall clips.json (default focal)")
    k = sub.add_parser("cache")
    k.add_argument("--root", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--depth", default="depthpro", choices=["depthpro", "moge2"])
    k.add_argument("--body", action="store_true")
    k.add_argument("--scales", default="")
    a = p.parse_args()
    a.scales = [float(x) for x in a.scales.split(",") if x]
    dict(diag=diag, apply=apply, cache=cache, bf=bf, fab=fab_run)[a.cmd](a)
