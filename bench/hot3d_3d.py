"""HOT3D-Clips camera-frame 3D accuracy of bench.video_recall runs that saved "joints3d" (run --save_j3d, or
bench.methods.vidihand2): GT hands (bench.datasets.hot3d, needs hand_tracking_toolkit; visible >= min_visible) on every
--every-th frame, matched per frame to predictions (greedy box IoU >= 0.5, same side), then wrist error and MPJPE (absolute,
camera frame, mm) and root-relative MPJPE, per run and on the hands every run matched (paired, bootstrap over frames).

    PYTHONPATH=$NBH/video_eval/pylib:... MANO_DIR=$NBH/fah_home/mano python -m bench.hot3d_3d --root $NBH/video_eval/hot3d \
        --names rel_off_j3d,SBgFG_j3d,vidihand2 --clips clip-002508,...   # the 8 held-out clips
"""
import argparse
import json
import os

import numpy as np

from bench.video_recall import iou


def match(gts, preds):
    out = {}
    if not gts or not preds:
        return out
    I = iou([g["bbox"] for g in gts], [p["bbox"] for p in preds])[0]
    for i, j in sorted(((i, j) for i in range(len(gts)) for j in range(len(preds))), key=lambda t: -I[t]):
        if I[i, j] < 0.5 or i in out or j in out.values() or bool(gts[i]["is_right"]) != bool(preds[j]["is_right"]):
            continue
        out[i] = j
    return out


def main(args):
    from bench.datasets.hot3d import Hot3DClip

    clips = json.load(open(os.path.join(args.root, "clips.json")))
    if args.clips:
        clips = [c for c in clips if c["name"] in args.clips.split(",")]
    names = args.names.split(",")
    rec = []
    for c in clips:
        runs = {n: {f["frame"]: f["hands"] for f in json.load(open(os.path.join(args.root, "runs", n, c["name"] + ".json")))["frames"]} for n in names}
        clip = Hot3DClip(c["video"], os.environ["MANO_DIR"], min_visible=args.min_visible)
        for i in range(0, len(clip), args.every):
            gts = [dict(bbox=h["bbox"], is_right=h["is_right"], j=np.asarray(h["joints3d"], np.float64)) for h in clip.frame(i)["hands"]]
            for k, g in enumerate(gts):
                r = dict(clip=c["name"], frame=i, k=k, err={})
                for n in names:
                    ps = [p for p in runs[n].get(i, []) if "joints3d" in p]
                    m = match(gts, ps)
                    if k in m:
                        pj = np.asarray(ps[m[k]]["joints3d"], np.float64)
                        if np.isfinite(pj).all():
                            gj = g["j"]
                            r["err"][n] = (1000 * float(np.linalg.norm(pj[0] - gj[0])), 1000 * float(np.linalg.norm(pj - gj, axis=1).mean()),
                                           1000 * float(np.linalg.norm((pj - pj[:1]) - (gj - gj[:1]), axis=1).mean()))
                rec.append(r)
        print(c["name"], "done", flush=True)
    n_gt = len(rec)
    print(f"{len(clips)} clips, {n_gt} GT hands (every {args.every} frames, visible >= {args.min_visible})")
    for n in names:
        e = np.array([r["err"][n] for r in rec if n in r["err"]]).reshape(-1, 3)
        print(f"  {n:22s} matched {len(e)} / {n_gt} ({len(e) / max(n_gt, 1):.3f})  wrist {np.median(e[:, 0]) if len(e) else np.nan:.1f} mm (median), "
              f"MPJPE {np.mean(e[:, 1]) if len(e) else np.nan:.1f} mm (mean), root-rel MPJPE {np.mean(e[:, 2]) if len(e) else np.nan:.1f} mm")
    both = [r for r in rec if all(n in r["err"] for n in names)]
    print(f"paired (hands matched by every run): {len(both)}")
    rng = np.random.default_rng(0)
    frames = sorted({(r["clip"], r["frame"]) for r in both})
    by = {f: [r for r in both if (r["clip"], r["frame"]) == f] for f in frames}
    for n in names:
        e = np.array([r["err"][n] for r in both]).reshape(-1, 3)
        print(f"  {n:22s} wrist {np.median(e[:, 0]):.1f} mm (median) / {np.mean(e[:, 0]):.1f} (mean), MPJPE {np.mean(e[:, 1]):.1f}, root-rel {np.mean(e[:, 2]):.1f}")
    a = names[0]
    for b in names[1:]:
        d = np.array([np.array(r["err"][b]) - np.array(r["err"][a]) for r in both]).reshape(-1, 3)
        boot = []
        for _ in range(args.boot):
            idx = rng.integers(0, len(frames), len(frames))
            x = np.array([np.array(r["err"][b]) - np.array(r["err"][a]) for t in idx for r in by[frames[t]]]).reshape(-1, 3)
            boot.append(x.mean(0))
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0) if boot else (np.full(3, np.nan), np.full(3, np.nan))
        print(f"  {b} - {a} (mean mm, 95% CI): wrist {d[:, 0].mean():+.1f} [{lo[0]:+.1f}, {hi[0]:+.1f}]  MPJPE {d[:, 1].mean():+.1f} "
              f"[{lo[1]:+.1f}, {hi[1]:+.1f}]  root-rel {d[:, 2].mean():+.1f} [{lo[2]:+.1f}, {hi[2]:+.1f}]")
    if args.out:
        json.dump(dict(names=names, clips=[c["name"] for c in clips], every=args.every, records=rec), open(args.out, "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--names", required=True, help="runs; the first is the reference for the paired differences")
    p.add_argument("--clips", default="")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--min_visible", type=float, default=0.5)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--out", default="")
    main(p.parse_args())
