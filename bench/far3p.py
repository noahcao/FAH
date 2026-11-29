"""Far third-person hands with 3D GT (static exo cameras, small hands, the UMI third-person setting): CMU Panoptic Studio
HD views (non-commercial research use only: eval only, never training data or a release) with the triangulated 3D
hand keypoints (hdHand3d), undistorted to a pinhole and downscaled by --scales so hands span about 10-40 px (about
38 px at 1080p, the person 3-5 m away). FAH runs in bench.run's pickle format (T_world_cam = the static GT pose;
bench.world --cams none scores world mode), scored in the camera frame by GT hand size.

    python -m bench.far3p build --pan_root $PAN --hand_root $NBH/world_eval/data/panoptic --out $F [--scales 1,1.5,2,3,4]
    python -m bench.far3p build_hot3d --data_root $DATA/hot3d --out $H [--scales 1,2,4,8] [--clips 20]   # HOT3D, downscaled
    python -m bench.far3p build_core4d --c4d $NBH/core4d/raw --out $C [--seqs 007,017,022,035] [--cams 1,4]   # CORE4D exo
    python -m bench.far3p run --root $F --name off [--scales 4] [--method_args '{"vd_low": 0.01}']
    python -m bench.far3p score --root $F --names off,S
    python -m bench.far3p compare --root $F --names off,S [--scales 4]
    python -m bench.far3p run --root $W --name off --hot3d_split bench/splits/hot3d_bench.json --hot3d_root $DATA/hot3d   # HOT3D tars
    python -m bench.far3p run --root $W --name off --videos clips.json; python -m bench.far3p stability --root $W --names off,vc
<pan_root>/<seq>/rig: rig.json (cameras: name, K, dist, T_world_cam (m), video) + gt.npz (hd_idx: HD frame per video frame);
<hand_root>/<seq>/hdHand3d.tar (Panoptic landmarks, cm, world frame). -> <out>/clips/<seq>_<cam>_s<f>/{%05d.jpg, gt.pkl},
<out>/runs/<name>/<clip>.pkl, <out>/runs/<name>/far3p.json.
GT hand of a camera: all 21 keypoints valid, in front of and inside the image, >= --min_seen keypoints seen by that
camera in the triangulation (the keypoint detector's views: a visibility proxy), frame not in lrSwitchedFrames; other
hands in the image are ignore regions. GT box = keypoint box padded by --pad x its longer side (about the hand's extent);
size = its longer side (px at the clip's scale). build_hot3d: HOT3D-Clips (bench.datasets.hot3d, MANO GT, moving Aria
camera, per-frame T_world_cam) downscaled the same way, GT box = projected visible MANO vertices, size = its longer side:
the resolution effect with exact GT. build_core4d: CORE4D-Real allocentric views (CC BY 4.0, eval only) with both
people's SMPL-X (mocap) hands as GT in the exo camera frame (21 joints from the SMPL-X wrist, hand joints and fingertip
vertices; covering = "partner" (person 1) / "wearer" (person 2, the ego-camera wearer)); no lens distortion released.
"""
import argparse
import glob
import json
import os
import pickle
import re
import tarfile
import time
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

from bench.common import match_hands, procrustes

SEQS = ["171204_pose3", "171026_pose3", "170307_dance5"]
LICENSE = "CMU Panoptic Studio: freely available for non-commercial and research purpose only (cite Joo et al.; Simon et al. CVPR 2017)"
KEEP = ("bbox", "score", "is_right", "joints3d", "joints2d", "presence", "side_score", "det_score", "track_id", "cam_t",
        "vd_prop", "vd_low", "focal_length")
BINS = [0, 12, 16, 20, 25, 30, 40, 60, 100, 1e9]


def hand_frames(tar_path, hd):
    tar = tarfile.open(tar_path)
    names = {int(m.group(1)): n for n in tar.getnames() for m in [re.search(r"(\d+)\.json$", n)] if m}
    sw = {int(l.split()[-1]) for l in tar.extractfile("hdHand3d/lrSwitchedFrames.txt").read().decode().splitlines() if l.strip()}
    out = {}
    for i in hd:
        if i not in names:
            continue
        hands = []
        for p in json.load(tar.extractfile(names[i]))["people"]:
            for k, right in (("left_hand", False), ("right_hand", True)):
                if k in p:
                    h = p[k]
                    hands.append(dict(pid=p["id"], is_right=right, X=np.asarray(h["landmarks"], np.float64).reshape(21, 3) / 100,
                                      valid=np.asarray(h["validity"], bool), seen=[set(v) for v in h["visibility"]],
                                      score=float(np.mean(h["averageScore"]))))
        out[i] = (hands, i in sw)
    return out


def scale_K(K, f):
    K = np.asarray(K, np.float64).copy()
    K[:2, :2] /= f
    K[:2, 2] = (K[:2, 2] + 0.5) / f - 0.5
    return K


def build_cam(job):
    a, seq, cam, hd, hands = job
    K, dist, T = np.asarray(cam["K"], np.float64), np.asarray(cam["dist"], np.float64), np.asarray(cam["T_world_cam"], np.float64)
    Tcw = np.linalg.inv(T)
    ci = int(cam["name"].split("_")[-1])
    cap = cv2.VideoCapture(os.path.join(a.pan_root, seq, "rig", cam["video"]))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = lambda f: f"{seq}_{cam['name']}_s{f:g}"
    dirs = {f: os.path.join(a.out, "clips", name(f)) for f in a.scales}
    if all(os.path.exists(os.path.join(d, "gt.pkl")) for d in dirs.values()):
        return
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    gts = {f: [] for f in a.scales}
    i = 0
    while i < a.start + a.n:
        ok, img = cap.read()
        if not ok:
            break
        if i < a.start:
            i += 1
            continue
        k = i - a.start
        und = cv2.undistort(img, K, dist)
        for f in a.scales:
            im = und if f == 1 else cv2.resize(und, (round(W / f), round(H / f)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(dirs[f], f"{k:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        hs, switched = hands.get(int(hd[i]), ([], False))
        per = {f: dict(key=f"{int(hd[i]):08d}", index=k, hands=[], ignore=[]) for f in a.scales}
        for h in hs:
            Xc = h["X"] @ Tcw[:3, :3].T + Tcw[:3, 3]
            z = Xc[:, 2]
            if (z < 0.05).any():
                continue
            uv = Xc[:, :2] / z[:, None] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if not inside.any():
                continue
            seen = sum(ci in s for s in h["seen"])
            ok_gt = h["valid"].all() and inside.all() and seen >= a.min_seen and not switched
            for f in a.scales:
                u = (uv + 0.5) / f - 0.5
                lo, hi = u.min(0), u.max(0)
                p = a.pad * (hi - lo).max()
                box = np.array([*(lo - p), *(hi + p)], np.float32)
                g = dict(is_right=h["is_right"], joints3d=Xc, joints2d=u, bbox=box, seen=seen, size=float((hi - lo).max() * (1 + 2 * a.pad)),
                         pid=h["pid"], gt_score=h["score"])
                (per[f]["hands"] if ok_gt else per[f]["ignore"]).append(g)
        for f in a.scales:
            gts[f].append(per[f])
        i += 1
    for f in a.scales:
        with open(os.path.join(dirs[f], "gt.pkl"), "wb") as fh:
            pickle.dump(dict(clip=name(f), seq=seq, cam=cam["name"], scale=f, K=scale_K(K, f).astype(np.float32),
                             size=(round(H / f), round(W / f)), T_world_cam=T, frames=gts[f], license=LICENSE), fh)
    print("built", seq, cam["name"], len(gts[a.scales[0]]), "frames", flush=True)


def build(a):
    jobs = []
    for seq in a.seqs.split(","):
        rig = json.load(open(os.path.join(a.pan_root, seq, "rig", "rig.json")))
        hd = np.load(os.path.join(a.pan_root, seq, "rig", "gt.npz"))["hd_idx"]
        hands = hand_frames(os.path.join(a.hand_root, seq, "hdHand3d.tar"), hd[a.start:a.start + a.n])
        jobs += [(a, seq, cam, hd, hands) for cam in rig["cameras"]]
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(build_cam, jobs))
    json.dump(dict(license=LICENSE, seqs=a.seqs.split(","), start=a.start, n=a.n, scales=a.scales, pad=a.pad),
              open(os.path.join(a.out, "info.json"), "w"), indent=1)


def build_hot3d_clip(job):
    a, path = job
    from bench.datasets.hot3d import Hot3DClip

    clip = Hot3DClip(path, a.mano_dir)
    base = os.path.splitext(os.path.basename(path))[0]
    dirs = {f: os.path.join(a.out, "clips", f"{base}_s{f:g}") for f in a.scales}
    if all(os.path.exists(os.path.join(d, "gt.pkl")) for d in dirs.values()):
        return
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    gts, K, hw = {f: [] for f in a.scales}, None, None
    for i in range(len(clip)):
        fr = clip.frame(i)
        K, hw = fr["K"], fr["image"].shape[:2]
        for f in a.scales:
            im = fr["image"] if f == 1 else cv2.resize(fr["image"], (round(hw[1] / f), round(hw[0] / f)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(dirs[f], f"{i:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            sc = lambda h: dict(is_right=h["is_right"], joints3d=np.asarray(h["joints3d"], np.float64), joints2d=(h["joints2d"] + 0.5) / f - 0.5,
                                bbox=((np.asarray(h["bbox"], np.float64) + 0.5) / f - 0.5).astype(np.float32), pid=0,
                                size=float(np.ptp(np.asarray(h["bbox"]).reshape(2, 2), axis=0).max() / f), visible=h["visible"])
            gts[f].append(dict(key=fr["key"], index=i, hands=[sc(h) for h in fr["hands"]], ignore=[sc(h) for h in fr["ignore"]],
                               T_world_cam=fr["T_world_cam"]))
    for f in a.scales:
        with open(os.path.join(dirs[f], "gt.pkl"), "wb") as fh:
            pickle.dump(dict(clip=f"{base}_s{f:g}", seq=clip.sequence_id, cam=clip.device, scale=f, K=scale_K(K, f).astype(np.float32),
                             size=(round(hw[0] / f), round(hw[1] / f)), T_world_cam=None, frames=gts[f],
                             license="HOT3D (Meta, CC BY-NC-SA 4.0 / HOT3D licence): research only"), fh)
    print("built", base, len(clip), "frames", flush=True)


def build_hot3d(a):
    split = json.load(open(a.split))
    clips = [c for dev in split["clips"] for c in split["clips"][dev]]
    clips = clips[::max(len(clips) // a.clips, 1)][:a.clips] if a.clips else clips
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(build_hot3d_clip, [(a, os.path.join(a.data_root, c)) for c in clips]))
    json.dump(dict(source="HOT3D-Clips", clips=clips, scales=a.scales), open(os.path.join(a.out, "info.json"), "w"), indent=1)


C4D_HAND = {False: [20, 37, 38, 39, 66, 25, 26, 27, 67, 28, 29, 30, 68, 34, 35, 36, 69, 31, 32, 33, 70],
            True: [21, 52, 53, 54, 71, 40, 41, 42, 72, 43, 44, 45, 73, 49, 50, 51, 74, 46, 47, 48, 75]}


def build_core4d_clip(job):
    import zipfile

    a, seq, c = job
    vd = os.path.join(a.c4d, "allocentric_RGBD_videos_mp4", a.date, seq, f"camera{c}")
    name = f"c4d_{seq}_cam{c}"
    d = os.path.join(a.out, "clips", name)
    if os.path.exists(os.path.join(d, "gt.pkl")):
        return
    os.makedirs(d, exist_ok=True)
    K = np.array(json.load(open(os.path.join(vd, "intrinsic.json")))["intrinsic_matrix"], np.float64).reshape(3, 3).T
    with zipfile.ZipFile(os.path.join(a.c4d, "camera_parameters.zip")) as z:
        T = np.loadtxt(z.open(f"camera_parameters/{a.date}/camera{c}_extrinsic.txt"))
    Tcw = np.linalg.inv(T)
    al = np.loadtxt(os.path.join(a.c4d, "human_object_motions", a.date, seq, "aligned_frame_ids.txt"), delimiter=",").astype(int)
    J = [np.load(os.path.join(a.c4d, "motions_v2", a.date, seq, f"person_{q}", "result.npz"))["joints"] for q in (1, 2)]
    n = min(len(al), len(J[0]), len(J[1]))
    want = {int(al[i, c - 1]): i for i in range(n)}
    cap = cv2.VideoCapture(os.path.join(vd, "color.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames, f, k = [], 0, 0
    while want and f <= max(want):
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            i = want[f]
            cv2.imwrite(os.path.join(d, f"{k:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            fr = dict(key=f"{seq}:{f}", index=k, hands=[], ignore=[], mocap=i)
            for pid, who in ((0, "partner"), (1, "wearer")):
                for right in (True, False):
                    Xc = J[pid][i][C4D_HAND[right]] @ Tcw[:3, :3].T + Tcw[:3, 3]
                    if (Xc[:, 2] < 0.1).any():
                        continue
                    uv = Xc[:, :2] / Xc[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
                    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                    if not inside.any():
                        continue
                    lo, hi = uv.min(0), uv.max(0)
                    p = a.pad * (hi - lo).max()
                    g = dict(is_right=right, joints3d=Xc, joints2d=uv, bbox=np.array([*(lo - p), *(hi + p)], np.float32),
                             size=float((hi - lo).max() * (1 + 2 * a.pad)), pid=pid, covering=who)
                    (fr["hands"] if inside.all() else fr["ignore"]).append(g)
            frames.append(fr)
            k += 1
        f += 1
    with open(os.path.join(d, "gt.pkl"), "wb") as fh:
        pickle.dump(dict(clip=name, seq=seq, cam=f"camera{c}", scale=1.0, K=K.astype(np.float32), size=(H, W), T_world_cam=T,
                         frames=frames, fps=15.3, license="CORE4D-Real (CC BY 4.0), eval only"), fh)
    print("built", name, len(frames), "frames", flush=True)


def build_core4d(a):
    jobs = [(a, s, int(c)) for s in a.seqs.split(",") for c in a.cams.split(",")]
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(build_core4d_clip, jobs))


def clip_dirs(root, scales=None, seqs=None):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "clips", "*"))):
        n = os.path.basename(d)
        m = re.search(r"_s([\d.]+)$", n)
        f = float(m.group(1)) if m else 1.0
        if (not scales or f in scales) and (not seqs or n[:m.start() if m else None].split("_hd_")[0] in seqs):
            out.append(d)
    return out


def virtual_camera(est, r, r_hi=0.0):
    import torch

    make = est._make_batch

    def patched(crops):
        batch = make(crops)
        K = batch["cam_int"]
        c = batch["bbox_center"][:, 0].to(K)
        b = batch["bbox_scale"][:, 0, 0].to(K)
        bf = b / K[:, 0, 0]
        k = torch.clamp(r * K[:, 0, 0] / b, min=1.0) if r_hi <= r else torch.clamp((r + (r_hi - r) * (1 - bf / r)) / bf, min=1.0)
        Kv = K.clone()
        Kv[:, 0, 0], Kv[:, 1, 1] = K[:, 0, 0] / k, K[:, 1, 1] / k
        Kv[:, :2, 2] = c - (c - K[:, :2, 2]) / k[:, None]
        batch["cam_int"] = torch.where((k > 1)[:, None, None], Kv, K)
        return batch
    est._make_batch = patched


def sources(a):
    if a.hot3d_split:
        from bench.common import ManoLayer
        from bench.datasets.hot3d import Hot3DClip

        split = json.load(open(a.hot3d_split))
        mano = ManoLayer(os.environ.get("MANO_DIR", "data/mano"), num_pca_comps=15)
        for c in [c for dev in split["clips"] for c in split["clips"][dev]]:
            name = os.path.splitext(os.path.basename(c))[0]

            def gen(path=os.path.join(a.hot3d_root, c)):
                clip = Hot3DClip(path, os.environ.get("MANO_DIR", "data/mano"), mano=mano)
                for i in range(len(clip)):
                    fr = clip.frame(i)
                    yield fr["image"], fr["K"], dict(key=fr["key"], index=i, hands=fr["hands"], ignore=fr["ignore"], T_world_cam=fr["T_world_cam"])
            yield name, dict(clip=name, seq=name, cam="aria", scale=1.0, dataset="hot3d"), gen
        return
    if a.videos:
        for c in json.load(open(a.videos)):
            def gen(c=c):
                cap = cv2.VideoCapture(c["video"])
                i = 0
                while i < c["start"] + c["n"]:
                    ok, img = cap.read()
                    if not ok:
                        break
                    if i >= c["start"]:
                        yield img, None, dict(key=str(i), index=i - c["start"], hands=[], ignore=[], T_world_cam=np.eye(4))
                    i += 1
            yield c["name"], dict(clip=c["name"], seq=c["name"], cam=c.get("view", ""), scale=1.0, dataset="video"), gen
        return
    for d in clip_dirs(a.root, a.scales, a.seqs.split(",") if a.seqs else None):
        g = pickle.load(open(os.path.join(d, "gt.pkl"), "rb"))

        def gen(d=d, g=g):
            for fr in g["frames"]:
                yield cv2.imread(os.path.join(d, f"{fr['index']:05d}.jpg")), g["K"], dict(fr, T_world_cam=fr.get("T_world_cam", g["T_world_cam"]))
        yield os.path.basename(d), dict(clip=g["clip"], seq=g["seq"], cam=g["cam"], scale=g["scale"], dataset="far3p"), gen


def run(a):
    import fah
    from fah.estimator import default_cam_int

    model = fah.load(a.model, mode=a.mode, mesh=a.mesh, **({"weights": a.weights} if a.weights else {}), **json.loads(a.method_args))
    if a.vcam > 0:
        virtual_camera(model.method.est, a.vcam, a.vcam_hi)
    od = os.path.join(a.root, "runs", a.name)
    os.makedirs(od, exist_ok=True)
    json.dump(dict(model=a.model, mode=a.mode, mesh=a.mesh, method_args=json.loads(a.method_args), vcam=a.vcam, vcam_hi=a.vcam_hi, focal_div=a.focal_div),
              open(os.path.join(od, "args.json"), "w"))
    for name, meta, gen in sources(a):
        out = os.path.join(od, name + ".pkl")
        if os.path.exists(out):
            continue
        model.reset()
        frames = []
        for img, K0, fr in gen():
            if a.max_frames and len(frames) >= a.max_frames:
                break
            K0 = np.asarray(K0 if K0 is not None else default_cam_int(*img.shape[:2]), np.float32)
            K = K0.copy()
            K[[0, 1], [0, 1]] /= a.focal_div
            t0 = time.perf_counter()
            preds = model(img, K)
            dt = time.perf_counter() - t0
            preds = [{k: p[k] for k in KEEP if k in p} for p in preds]
            if a.focal_div != 1:
                for q in preds:
                    j = np.asarray(q["joints3d"], np.float64)
                    r = j[0] * [1, 1, a.focal_div]
                    q["joints3d"] = (j - j[0] + r).astype(np.float32)
            frames.append(dict(key=fr["key"], index=fr["index"], K=K0, gt=fr["hands"], ignore=fr["ignore"], pred=preds, latency=dt,
                               image_size=img.shape[:2], T_world_cam=fr.get("T_world_cam")))
        tmp = out + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(dict(meta, method=model.name, frames=frames, stride=1, video=True), fh)
        os.replace(tmp, out)
        print(f"[{a.name}] {name}: {len(frames)} frames, median {np.median([f['latency'] for f in frames]) * 1000:.1f} ms", flush=True)


def stability(a):
    for name in a.names.split(","):
        rd = os.path.join(a.root, "runs", name)
        per = defaultdict(lambda: ([], [], [0]))
        for path in sorted(glob.glob(os.path.join(rd, "*.pkl"))):
            c = pickle.load(open(path, "rb"))
            tr = defaultdict(list)
            for fr in c["frames"]:
                for p in fr["pred"]:
                    if "track_id" in p and np.isfinite(p["joints3d"]).all():
                        tr[p["track_id"]].append((fr["index"], np.asarray(p["joints3d"][0], np.float64)))
            for key in (c["clip"], "all"):
                acc, dlog, n = per[key]
                for v in tr.values():
                    idx = np.array([x[0] for x in v])
                    W = np.stack([x[1] for x in v])
                    n[0] += len(v)
                    ok = (idx[2:] - idx[:-2]) == 2
                    acc += list(np.linalg.norm(W[2:] - 2 * W[1:-1] + W[:-2], axis=1)[ok] * 1000)
                    dlog += list(np.abs(np.diff(np.log(W[:, 2])))[(idx[1:] - idx[:-1]) == 1])
        for key, (acc, dlog, n) in per.items():
            if acc:
                print(f"{name} {key}: hand-frames {n[0]}, wrist acc median {np.median(acc):.1f} mm/f^2 (p90 {np.percentile(acc, 90):.1f}), "
                      f"|d log z| median {np.median(dlog) * 100:.2f} % / f (p90 {np.percentile(dlog, 90) * 100:.2f})")


def hand_errors(p, g):
    pj, gj = np.asarray(p["joints3d"], np.float64), np.asarray(g["joints3d"], np.float64)
    d = pj[0] - gj[0]
    bone = lambda j: np.linalg.norm(j[[0, 0, 0, 0, 0]] - j[[5, 9, 13, 17, 1]], axis=1).sum()
    return dict(wrist=np.linalg.norm(d) * 1000, dz=d[2] * 1000, adz=abs(d[2]) * 1000, rel_dz=d[2] / gj[0, 2] * 100,
                xy=np.linalg.norm(d[:2]) * 1000, mpjpe=np.linalg.norm(pj - gj, axis=1).mean() * 1000,
                rr=np.linalg.norm((pj - pj[:1]) - (gj - gj[:1]), axis=1).mean() * 1000,
                pa=np.linalg.norm(procrustes(pj, gj) - gj, axis=1).mean() * 1000, size_ratio=bone(pj) / bone(gj),
                z_gt=gj[0, 2], side_ok=float(bool(p["is_right"]) == bool(g["is_right"])))


def box_size(g):
    if "size" in g:
        return g["size"]
    b = np.asarray(g["bbox"], np.float64)
    return float(max(b[2] - b[0], b[3] - b[1]))


def collect(run_dir, scales=None):
    rows, fps = [], []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.pkl"))):
        c = pickle.load(open(path, "rb"))
        c.setdefault("seq", c["clip"])
        c.setdefault("cam", c.get("dataset", ""))
        c.setdefault("scale", 1.0)
        if scales and c["scale"] not in scales:
            continue
        for fr in c["frames"]:
            m, fp = match_hands(fr["pred"], fr["gt"])
            if fp and fr["ignore"]:
                used = {pi for _, pi in m if pi is not None}
                _, fp = match_hands([p for k, p in enumerate(fr["pred"]) if k not in used], fr["ignore"])
            fps.append((c["seq"], fr["index"] // 30, c["clip"], fp))
            for gi, pi in m:
                g = fr["gt"][gi]
                r = dict(seq=c["seq"], cam=c["cam"], scale=c["scale"], clip=c["clip"], index=fr["index"], blk=fr["index"] // 30,
                         pid=g.get("pid", 0), right=bool(g["is_right"]), size=box_size(g), hit=pi is not None, cov=g.get("covering", ""))
                if pi is not None and np.isfinite(fr["pred"][pi]["joints3d"]).all():
                    r.update(hand_errors(fr["pred"][pi], g), wrist_p=np.asarray(fr["pred"][pi]["joints3d"][0], np.float64),
                             wrist_g=np.asarray(g["joints3d"][0], np.float64))
                rows.append(r)
    return rows, fps


def jitter(rows):
    tr = defaultdict(list)
    for r in rows:
        if "wrist_p" in r:
            tr[r["clip"], r["pid"], r["right"]].append((r["index"], r["wrist_p"], r["wrist_g"]))
    acc_p, acc_g = [], []
    for v in tr.values():
        v.sort(key=lambda x: x[0])
        idx = np.array([x[0] for x in v])
        P, G = np.stack([x[1] for x in v]), np.stack([x[2] for x in v])
        ok = (idx[2:] - idx[:-2]) == 2
        acc_p += list(np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=1)[ok] * 1000)
        acc_g += list(np.linalg.norm(G[2:] - 2 * G[1:-1] + G[:-2], axis=1)[ok] * 1000)
    return (float(np.median(acc_p)) if acc_p else None), (float(np.median(acc_g)) if acc_g else None)


def summary(rows, fps=None):
    hit = [r for r in rows if "wrist" in r]
    s = dict(gt=len(rows), recall=sum(r["hit"] for r in rows) / max(len(rows), 1), n=len(hit),
             size_med=float(np.median([r["size"] for r in rows])) if rows else None)
    if fps is not None:
        nfp = sum(x[3] for x in fps)
        s["precision"] = sum(r["hit"] for r in rows) / max(sum(r["hit"] for r in rows) + nfp, 1)
    for k in ("wrist", "adz", "xy", "mpjpe", "rr", "pa"):
        v = np.array([r[k] for r in hit])
        s[k] = float(v.mean()) if len(v) else None
        s[k + "_med"] = float(np.median(v)) if len(v) else None
    for k in ("rel_dz", "dz"):
        v = np.array([r[k] for r in hit])
        s[k + "_med"] = float(np.median(v)) if len(v) else None
    v = np.array([r["rel_dz"] for r in hit])
    s["abs_rel_dz_med"] = float(np.median(np.abs(v))) if len(v) else None
    v = np.array([r["size_ratio"] for r in hit])
    s["size_ratio_med"] = float(np.median(v)) if len(v) else None
    s["side_acc"] = float(np.mean([r["side_ok"] for r in hit])) if hit else None
    s["jitter_pred"], s["jitter_gt"] = jitter(hit)
    return s


def score(a):
    cols = ("gt", "recall", "precision", "size_med", "wrist", "wrist_med", "adz_med", "abs_rel_dz_med", "rel_dz_med", "xy_med",
            "mpjpe", "rr", "pa", "size_ratio_med", "side_acc", "jitter_pred", "jitter_gt")
    fmt = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) and abs(v) < 10 else f"{v:.1f}" if isinstance(v, float) else str(v)
    for name in a.names.split(","):
        rd = os.path.join(a.root, "runs", name)
        rows, fps = collect(rd, a.scales)
        res = dict(all=summary(rows, fps), by_scale={}, by_size={}, by_seq={}, by_cov={})
        for q in sorted({r["cov"] for r in rows if r["cov"]}):
            res["by_cov"][q] = summary([r for r in rows if r["cov"] == q])
            res["by_cov"][q.split(":")[0] + ":*"] = summary([r for r in rows if r["cov"].split(":")[0] == q.split(":")[0]])
        for f in sorted({r["scale"] for r in rows}):
            res["by_scale"][f"{f:g}"] = summary([r for r in rows if r["scale"] == f], [x for x in fps if x[2].endswith(f"_s{f:g}")])
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            sub = [r for r in rows if lo <= r["size"] < hi]
            if sub:
                res["by_size"][f"{lo:g}-{hi:g}"] = summary(sub)
        for q in sorted({r["seq"] for r in rows}):
            res["by_seq"][q] = summary([r for r in rows if r["seq"] == q], [x for x in fps if x[0] == q])
        json.dump(res, open(os.path.join(rd, "far3p.json"), "w"), indent=1)
        print(f"== {name}\n| group | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
        for grp, d in [("all", {"": res["all"]})] + [(k, res[k]) for k in ("by_scale", "by_size", "by_seq", "by_cov")]:
            for k, s in d.items():
                print(f"| {grp} {k} | " + " | ".join(fmt(s.get(c)) for c in cols) + " |")


def compare(a):
    na, nb = a.names.split(",")[:2]
    A, fa = collect(os.path.join(a.root, "runs", na), a.scales)
    B, fb = collect(os.path.join(a.root, "runs", nb), a.scales)
    key = lambda r: (r["clip"], r["index"], r["pid"], r["right"])
    ib = {key(r): r for r in B}
    pairs = [(r, ib[key(r)]) for r in A if key(r) in ib]
    blocks = sorted({(r["seq"], r["blk"]) for r, _ in pairs})
    bi = {b: i for i, b in enumerate(blocks)}
    nbk = len(blocks)
    fpa, fpb = np.zeros(nbk), np.zeros(nbk)
    for x in fa:
        if (x[0], x[1]) in bi:
            fpa[bi[x[0], x[1]]] += x[3]
    for x in fb:
        if (x[0], x[1]) in bi:
            fpb[bi[x[0], x[1]]] += x[3]
    blk = np.array([bi[r["seq"], r["blk"]] for r, _ in pairs], dtype=int)
    ha = np.array([r["hit"] for r, _ in pairs], float)
    hb = np.array([r["hit"] for _, r in pairs], float)
    both = np.array(["wrist" in r and "wrist" in s for r, s in pairs], dtype=bool)
    met = {k: (np.array([r.get(k, np.nan) for r, _ in pairs]), np.array([s.get(k, np.nan) for _, s in pairs]))
           for k in ("wrist", "adz", "xy", "mpjpe", "pa")}
    sums = lambda w: np.bincount(blk, w, nbk)
    S = dict(n=sums(np.ones(len(pairs))), ha=sums(ha), hb=sums(hb), nb=sums(both.astype(float)))
    for k, (x, y) in met.items():
        S[k + "_a"], S[k + "_b"] = sums(np.where(both, x, 0)), sums(np.where(both, y, 0))
    stat = lambda w: dict(recall=(np.dot(w, S["hb"]) - np.dot(w, S["ha"])) / np.dot(w, S["n"]),
                          precision=np.dot(w, S["hb"]) / max(np.dot(w, S["hb"] + fpb), 1) - np.dot(w, S["ha"]) / max(np.dot(w, S["ha"] + fpa), 1),
                          **{k: (np.dot(w, S[k + "_b"]) - np.dot(w, S[k + "_a"])) / max(np.dot(w, S["nb"]), 1) for k in met})
    pt = stat(np.ones(nbk))
    rng = np.random.default_rng(0)
    boot = [stat(np.bincount(rng.integers(0, nbk, nbk), minlength=nbk).astype(float)) for _ in range(a.boot)]
    base = dict(recall=ha.mean(), precision=ha.sum() / max(ha.sum() + fpa.sum(), 1),
                **{k: float(np.nanmean(x[both])) for k, (x, _) in met.items()})
    print(f"{nb} - {na} ({len(pairs)} GT hands, {int(both.sum())} matched in both, {nbk} blocks of 30 frames; errors mm on the common matches)")
    out = {}
    for k in pt:
        lo, hi = np.percentile([b[k] for b in boot], [2.5, 97.5])
        out[k] = dict(a=float(base[k]), diff=float(pt[k]), ci=[float(lo), float(hi)])
        print(f"  {k}: {base[k]:.4g} -> {base[k] + pt[k]:.4g}  diff {pt[k]:+.4g} [{lo:+.4g}, {hi:+.4g}]")
    json.dump(out, open(os.path.join(a.root, "runs", nb, f"compare_{os.path.basename(os.path.normpath(na))}.json"), "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--pan_root", required=True)
    b.add_argument("--hand_root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seqs", default=",".join(SEQS))
    b.add_argument("--start", type=int, default=0)
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--scales", default="1,1.5,2,3,4")
    b.add_argument("--min_seen", type=int, default=5)
    b.add_argument("--pad", type=float, default=0.1)
    b.add_argument("--workers", type=int, default=8)
    h = sub.add_parser("build_hot3d")
    h.add_argument("--data_root", required=True)
    h.add_argument("--split", default="bench/splits/hot3d_bench.json")
    h.add_argument("--mano_dir", default=os.environ.get("MANO_DIR", "data/mano"))
    h.add_argument("--out", required=True)
    h.add_argument("--clips", type=int, default=20)
    h.add_argument("--scales", default="1,2,4,8")
    h.add_argument("--workers", type=int, default=8)
    c4 = sub.add_parser("build_core4d")
    c4.add_argument("--c4d", required=True)
    c4.add_argument("--date", default="20231002")
    c4.add_argument("--out", required=True)
    c4.add_argument("--seqs", default="007,017,022,035")
    c4.add_argument("--cams", default="1,4")
    c4.add_argument("--pad", type=float, default=0.1)
    c4.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--model", default="fah")
    r.add_argument("--mode", default="video")
    r.add_argument("--mesh", default="none")
    r.add_argument("--weights", default="")
    r.add_argument("--method_args", default="{}")
    r.add_argument("--scales", default="")
    r.add_argument("--seqs", default="")
    r.add_argument("--max_frames", type=int, default=0)
    r.add_argument("--hot3d_split", default="", help="frames from HOT3D-Clips tars of this split (GT, per-frame T_world_cam) instead of clips/")
    r.add_argument("--hot3d_root", default="")
    r.add_argument("--videos", default="", help="frames from a bench.video_recall clips.json (no GT, default focal) instead of clips/")
    r.add_argument("--vcam", type=float, default=0.0, help="> 0: the pose network's camera inputs (CLIFF condition, ray map) "
                   "from a per-crop virtual camera with crop size / focal >= this (focal / k, the crop-centre ray kept); depth and "
                   "x, y use the real camera")
    r.add_argument("--vcam_hi", type=float, default=0.0, help="> vcam: crops below vcam are mapped to vcam + (vcam_hi - vcam) x "
                   "(1 - (crop / focal) / vcam) instead of vcam (continuous; the farthest crops approach vcam_hi)")
    r.add_argument("--focal_div", type=float, default=1.0, help="the model sees fx, fy / this (a wider virtual field of view); "
                   "the root depth is multiplied back (same pixel ray), the root-relative joints kept")
    for name in ("score", "compare", "stability"):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True)
        s.add_argument("--names", required=True)
        s.add_argument("--scales", default="")
        s.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    if hasattr(a, "scales"):
        a.scales = [float(x) for x in str(a.scales).split(",") if x]
    dict(build=build, build_hot3d=build_hot3d, build_core4d=build_core4d, run=run, score=score, compare=compare, stability=stability)[a.cmd](a)
