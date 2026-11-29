"""Body context for hand detection: persons (RT-DETR) and their COCO-17 keypoints (ViTPose), both from transformers
(Apache-2.0 code and weights: PekingU/rtdetr_r50vd_coco_o365, usyd-community/vitpose-base-simple). A hand sits at the
end of its forearm even when it is gloved or holds a tool, so the wrists give hand regions the hand detector misses."""
import numpy as np
import torch

L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10  # COCO-17


class BodyPose:
    def __init__(self, device="cuda", det="PekingU/rtdetr_r50vd_coco_o365", pose="usyd-community/vitpose-base-simple",
                 person_thresh=0.4, max_persons=8, gpu_pre=False, amp=""):
        from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation

        self.device, self.person_thresh, self.max_persons = device, person_thresh, max_persons
        self.det_proc = AutoProcessor.from_pretrained(det)
        self.det = RTDetrForObjectDetection.from_pretrained(det).to(device).eval()
        self.pose_proc = AutoProcessor.from_pretrained(pose)
        self.pose = VitPoseForPoseEstimation.from_pretrained(pose).to(device).eval()
        self.person = next(k for k, v in self.det.config.id2label.items() if v == "person")
        self.gpu_pre, self.amp = gpu_pre, {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)

    def _det_input(self, image_bgr, rgb):
        if not self.gpu_pre:
            return self.det_proc(images=rgb, return_tensors="pt").to(self.device)
        import torch.nn.functional as F
        from fah.frame_cache import frame_tensor

        f = frame_tensor(image_bgr, self.device)[:, [2, 1, 0]]
        sz = self.det_proc.size
        x = F.interpolate(f, size=(sz.height, sz.width), mode="bilinear", antialias=True, align_corners=False).round().clamp(0, 255)
        return dict(pixel_values=x * self.det_proc.rescale_factor)

    def _pose_input(self, image_bgr, rgb, xywh):
        if not self.gpu_pre:
            return self.pose_proc(rgb, boxes=[xywh], return_tensors="pt").to(self.device)
        import torch.nn.functional as F
        from fah.frame_cache import frame_tensor
        from transformers.models.vitpose.image_processing_vitpose import box_to_center_and_scale, get_warp_matrix

        f = frame_tensor(image_bgr, self.device)[:, [2, 1, 0]]
        H, W = f.shape[-2:]
        sz, pp = self.pose_proc.size, self.pose_proc
        v, u = torch.meshgrid(torch.arange(sz.height, device=f.device, dtype=torch.float32),
                              torch.arange(sz.width, device=f.device, dtype=torch.float32), indexing="ij")
        grids = []
        for b in xywh:
            c, sc = box_to_center_and_scale(b, image_width=sz.width, image_height=sz.height, normalize_factor=pp.normalize_factor)
            M = np.vstack([get_warp_matrix(0, c * 2.0, np.array((sz.width, sz.height)) - 1.0, sc * 200.0), [0, 0, 1]])
            Mi = torch.as_tensor(np.linalg.inv(M), dtype=torch.float32, device=f.device)
            xs, ys = Mi[0, 0] * u + Mi[0, 1] * v + Mi[0, 2], Mi[1, 0] * u + Mi[1, 1] * v + Mi[1, 2]
            grids.append(torch.stack([2 * xs / (W - 1) - 1, 2 * ys / (H - 1) - 1], -1))
        g = torch.stack(grids)
        x = F.grid_sample(f.expand(len(grids), -1, -1, -1), g, mode="bilinear", padding_mode="zeros", align_corners=True).round().clamp(0, 255)
        mean = torch.tensor(pp.image_mean, device=f.device).view(1, 3, 1, 1)
        std = torch.tensor(pp.image_std, device=f.device).view(1, 3, 1, 1)
        return dict(pixel_values=(x * pp.rescale_factor - mean) / std)

    @torch.no_grad()
    def __call__(self, image_bgr):
        """[dict(box=xyxy, score, kps=(17, 2), conf=(17,))] of the persons in the image, best first."""
        rgb = None if getattr(self, "gpu_pre", False) else np.ascontiguousarray(image_bgr[..., ::-1])
        h, w = image_bgr.shape[:2]
        inp = self._det_input(image_bgr, rgb)
        with torch.autocast("cuda", dtype=self.amp, enabled=getattr(self, "amp", None) is not None):
            o = self.det(**inp)
        if getattr(self, "amp", None) is not None:
            o.logits, o.pred_boxes = o.logits.float(), o.pred_boxes.float()
        r = self.det_proc.post_process_object_detection(o, target_sizes=torch.tensor([(h, w)]), threshold=self.person_thresh)[0]
        keep = r["labels"] == self.person
        boxes, scores = r["boxes"][keep].float().cpu().numpy(), r["scores"][keep].float().cpu().numpy()
        order = np.argsort(-scores)[:self.max_persons]
        boxes, scores = boxes[order], scores[order]
        if not len(boxes):
            return []
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        inp = self._pose_input(image_bgr, rgb, xywh)
        with torch.autocast("cuda", dtype=self.amp, enabled=getattr(self, "amp", None) is not None):
            o = self.pose(**inp)
        if getattr(self, "amp", None) is not None:
            o.heatmaps = o.heatmaps.float()
        res = self.pose_proc.post_process_pose_estimation(o, boxes=[xywh])[0]
        return [dict(box=b, score=float(s), kps=np.asarray(p["keypoints"].float().cpu(), np.float64), conf=np.asarray(p["scores"].float().cpu(), np.float64))
                for b, s, p in zip(boxes, scores, res)]


def arms(persons, kp_thresh=0.3, hand_k=0.35):
    """Visible forearms: [dict(is_right, wrist, elbow, conf, length, hand)] (hand = wrist + hand_k x (wrist - elbow); 0.35 =
    the median hand-box centre on COCO-WholeBody train)."""
    out = []
    for p in persons:
        for is_right, e, wi in ((False, L_ELBOW, L_WRIST), (True, R_ELBOW, R_WRIST)):
            if p["conf"][wi] < kp_thresh or p["conf"][e] < kp_thresh:
                continue
            w, el = p["kps"][wi], p["kps"][e]
            length = float(np.linalg.norm(w - el))
            if length < 2:
                continue
            out.append(dict(is_right=is_right, wrist=w, elbow=el, conf=float(min(p["conf"][wi], p["conf"][e])), length=length,
                            hand=w + hand_k * (w - el)))
    return out


def wrist_rois(arm_list, k=0.35, size=0.75, hw=None, min_size=8.0):
    """A square hand ROI per forearm: centre wrist + k x (wrist - elbow), side size x forearm length (>= min_size). The
    defaults are the median hand box relative to the forearm on COCO-WholeBody train (centre 0.35, longer side 0.73)."""
    boxes = []
    for a in arm_list:
        c = a["wrist"] + k * (a["wrist"] - a["elbow"])
        s = max(size * a["length"], min_size) / 2
        b = np.array([c[0] - s, c[1] - s, c[0] + s, c[1] + s], np.float32)
        if hw is not None:
            b = np.clip(b, 0, [hw[1] - 1, hw[0] - 1, hw[1] - 1, hw[0] - 1]).astype(np.float32)
        boxes.append(b)
    return np.asarray(boxes, np.float32).reshape(-1, 4)


def near_arm(boxes, arm_list, d):
    """(n,) bool: the box centre lies within d x forearm length of an arm's hand point."""
    return nearest_arm(boxes, arm_list, d) >= 0


def nearest_arm(boxes, arm_list, d):
    """(n,) int: the arm whose hand point is nearest to the box centre (in forearm lengths) if within d, else -1."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if not len(boxes) or not arm_list:
        return np.full(len(boxes), -1)
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    hp = np.array([a["hand"] for a in arm_list])
    L = np.array([a["length"] for a in arm_list])
    r = np.linalg.norm(c[:, None] - hp[None], axis=-1) / L[None]
    j = r.argmin(1)
    return np.where(r[np.arange(len(boxes)), j] < d, j, -1)


ARM_FEATURES = ("arm_attached", "arm_dist", "arm_conf", "person")


def arm_features(boxes, arm_list, persons=None, d=1.0, cap=3.0):
    """(n, 4) float32 per box, for a verifier: [nearest forearm's hand point within d forearm lengths (0 / 1), that
    distance in forearm lengths (capped at cap; cap if no forearm), that forearm's keypoint confidence (0 if none), any
    person in the frame (0 / 1)]."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    out = np.zeros((len(boxes), 4), np.float32)
    out[:, 1] = cap
    out[:, 3] = float(bool(persons))
    if not len(boxes) or not arm_list:
        return out
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    hp = np.array([a["hand"] for a in arm_list])
    L = np.array([a["length"] for a in arm_list])
    r = np.linalg.norm(c[:, None] - hp[None], axis=-1) / L[None]
    j = r.argmin(1)
    dist = r[np.arange(len(boxes)), j]
    out[:, 0] = dist < d
    out[:, 1] = np.minimum(dist, cap)
    out[:, 2] = np.array([arm_list[k]["conf"] for k in j])
    return out
