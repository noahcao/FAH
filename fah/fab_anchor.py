"""FAB-anchored hand depth (opt-in): FAH's per-frame hands placed at the metric wrist depth of the FAB body model
(github.com/noahcao/FAB) in the same camera, for third-person / static cameras where a hand's own depth is ambiguous
(far, small hands). Each hand is matched one-to-one to a FAB MHR70 wrist (41 right, 62 left) by 2D distance in hand
sizes plus side_cost for a left / right disagreement, within max_dist; a matched hand's 3D outputs move along its own
wrist ray to FAB's wrist depth (2D, pose and shape unchanged); unmatched hands are untouched. With every > 1 FAB runs on
every k-th frame and the last depth of each FAB wrist is held (default: 5 for a predictor source, 1 for precomputed
people). body=True: only FAB people whose torso (MHR70 shoulders 5, 6 and hips 9, 10) projects inside the image, and
is not predicted outside the crop by FAB's visibility head (P(outside) > 0.5, when given), are anchors: an egocentric
view sees arms but no body, and FAB's person there is a guess. bf_max: only hands whose crop (FAH's crop rule: about
max(1.2 w, 1.1 h) of the box) spans less than this crop size / focal are anchored, i.e. hands outside the range where
FAH's own depth had metric supervision (r = 0.25, the same range as fah.estimator.virtual_cam_int); in-range hands keep
FAH's depth. min_z: hands that FAH places within arm's reach of the camera (z < min_z, 0.8 m) are never anchored: they
belong to the camera wearer or to someone too close to be in full view, where FAB's person is a guess (FAH's
out-of-range depth reads at most about 25 % too close, so a hand at 1 m or more stays above it). head (off by default):
also require FAB's head keypoints in view. Diagnostics per hand: h["fab_anchor"].

Sources: a FAB predictor (fab.predictor.FABPredictor: predict(image_rgb, K), run on every k-th frame), a fab-video results pickle
(frames[i]["people"]), or a list of per-frame people lists; a person is a dict with keypoints3d (70, 3) camera-frame m
and keypoints2d (70, 2) px, optionally keypoint_visibility (84, 3) (or kp3d / kp2d, or the compact form: w3d / w2d
{is_right: (3,) / (2,)}, torso2d (4, 2), torso_out (4,) or None, hw (2,)).
FAB weights: research / non-commercial use only (FAB WEIGHTS_LICENSE), like FAH's.
"""
import pickle

import numpy as np

WRIST = {True: 41, False: 62}
TORSO = [5, 6, 9, 10]
HEAD = [0, 1, 2, 3, 4]
SHIFT_KEYS = ("joints3d", "verts3d", "verts3d_dense", "verts3d_mhr", "verts3d_mhr_mano", "joints3d_mhr_fit", "joints3d_mhr_rig",
              "surface3d_head")


def fab_wrists(person):
    if "w3d" in person:
        return {s: (np.asarray(person["w3d"][s], np.float64), np.asarray(person["w2d"][s], np.float64)) for s in (True, False)}
    k3 = np.asarray(person["keypoints3d"] if "keypoints3d" in person else person["kp3d"], np.float64)
    k2 = np.asarray(person["keypoints2d"] if "keypoints2d" in person else person["kp2d"], np.float64)
    return {s: (k3[WRIST[s]], k2[WRIST[s]]) for s in (True, False)}


def in_view(person, idx, hw, need="all"):
    if hw is None:
        return False
    k2 = np.asarray(person["keypoints2d"] if "keypoints2d" in person else person["kp2d"], np.float64)[idx]
    vis = person.get("keypoint_visibility")
    out = None if vis is None or np.ndim(vis) < 2 else np.asarray(vis, np.float64)[idx, 2]
    ok = (k2[:, 0] >= 0) & (k2[:, 0] < hw[1]) & (k2[:, 1] >= 0) & (k2[:, 1] < hw[0])
    if out is not None:
        ok &= out <= 0.5
    return bool(ok.any() if need == "any" else ok.all())


def has_body(person, hw):
    hw = person.get("hw", hw)
    if "torso2d" in person and "keypoints2d" not in person:
        t2, out = np.asarray(person["torso2d"], np.float64), person.get("torso_out")
    elif "keypoints2d" not in person and "kp2d" not in person:
        return True
    else:
        k2 = np.asarray(person["keypoints2d"] if "keypoints2d" in person else person["kp2d"], np.float64)
        t2 = k2[TORSO]
        vis = person.get("keypoint_visibility")
        out = None if vis is None or np.ndim(vis) < 2 else np.asarray(vis)[TORSO, 2]
    if hw is None:
        return False
    inside = (t2[:, 0] >= 0) & (t2[:, 0] < hw[1]) & (t2[:, 1] >= 0) & (t2[:, 1] < hw[0])
    return bool(inside.all() and (out is None or (np.asarray(out) <= 0.5).all()))


def crop_bf(h, K):
    b = np.asarray(h["bbox"], np.float64)
    return max(1.2 * (b[2] - b[0]), 1.1 * (b[3] - b[1])) / float(np.asarray(K)[0, 0])


def hand_size(h):
    b = np.asarray(h["bbox"], np.float64)
    return max(b[2] - b[0], b[3] - b[1], 1.0)


def shift_hand(h, z):
    j = np.asarray(h["joints3d"], np.float64)
    d = j[0] * (z / j[0, 2] - 1.0)
    for k in SHIFT_KEYS:
        if h.get(k) is not None:
            v = np.asarray(h[k])
            h[k] = (v.astype(np.float64) + d).astype(v.dtype)


class FABAnchor:
    def __init__(self, source, every=None, max_dist=2.0, side_cost=1.0, min_vis=0.0, body=True, bf_max=0.25, head=False, min_z=0.8):
        if isinstance(source, str):
            r = pickle.load(open(source, "rb"))
            source = [f["people"] for f in r["frames"]] if isinstance(r, dict) else r
        if every is None:
            every = 1 if isinstance(source, (list, tuple)) else 5
        self.source, self.every, self.max_dist, self.side_cost, self.min_vis, self.body = source, every, max_dist, side_cost, min_vis, body
        self.bf_max, self.head, self.min_z = bf_max, head, min_z
        self.reset()

    def reset(self):
        self.held, self.stats = {}, dict(hands=0, matched=0, side_agree=0, people=0, bodies=0, out_of_range=0, within_reach=0)

    def people(self, t, image_rgb, K):
        if isinstance(self.source, (list, tuple)):
            return self.source[t] if t < len(self.source) else []
        if image_rgb is None:
            return []
        return self.source.predict(image_rgb, np.asarray(K, np.float64))

    def anchor(self, hands, K, t, image_bgr=None, hw=None):
        hw = image_bgr.shape[:2] if image_bgr is not None else hw
        if t % self.every == 0:
            ppl = self.people(t, None if image_bgr is None else np.ascontiguousarray(image_bgr[..., ::-1]), K)
            cand = []
            for pi, q in enumerate(ppl):
                self.stats["people"] += 1
                if self.body and not has_body(q, hw):
                    continue
                if self.head and ("keypoints2d" in q or "kp2d" in q) and not in_view(q, HEAD, q.get("hw", hw), "any" if self.head == "any" else "all"):
                    continue
                self.stats["bodies"] += 1
                vis = q.get("keypoint_visibility")
                for s, (w3, w2) in fab_wrists(q).items():
                    if vis is not None and float(np.asarray(vis)[WRIST[s], 0]) < self.min_vis:
                        continue
                    if np.isfinite(w3).all() and w3[2] > 0.05:
                        cand.append((pi, s, w3, w2))
            self.held = {(pi, s): (w3, w2) for pi, s, w3, w2 in cand}
        cand = [(pi, s, w3, w2) for (pi, s), (w3, w2) in self.held.items()]
        pairs = []
        for hi, h in enumerate(hands):
            if h.get("joints3d") is None or not np.isfinite(h["joints3d"]).all():
                continue
            if self.bf_max and crop_bf(h, K) >= self.bf_max:
                continue
            self.stats["out_of_range"] += 1
            if self.min_z and float(np.asarray(h["joints3d"])[0, 2]) < self.min_z:
                self.stats["within_reach"] += 1
                continue
            uv = np.asarray(h["joints2d"], np.float64)[0]
            size = hand_size(h)
            for ci, (pi, s, w3, w2) in enumerate(cand):
                c = np.linalg.norm(w2 - uv) / size + (self.side_cost if s != bool(h["is_right"]) else 0.0)
                if c <= self.max_dist:
                    pairs.append((c, hi, ci))
        used_h, used_c = set(), set()
        for c, hi, ci in sorted(pairs):
            if hi in used_h or ci in used_c:
                continue
            used_h.add(hi)
            used_c.add(ci)
            h, (pi, s, w3, w2) = hands[hi], cand[ci]
            z0 = float(np.asarray(h["joints3d"])[0, 2])
            shift_hand(h, float(w3[2]))
            agree = s == bool(h["is_right"])
            h["fab_anchor"] = dict(matched=True, person=pi, fab_side=s, side_agree=agree, dist=float(c), z_fah=z0, z_fab=float(w3[2]))
            self.stats["matched"] += 1
            self.stats["side_agree"] += int(agree)
        self.stats["hands"] += len(hands)
        return hands
