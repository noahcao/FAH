"""Worn-hand verifier: is a candidate hand box a hand (bare, in a worn glove or holding a tool) rather than an empty
glove, a textile, a plush toy, a gripper head or another hand-like object? Frozen DINOv2-S features (CLS + mean patch
token) of a tight and a context square crop of the box (default 1.2x and 2.5x its longer side) and a small MLP head
(train.train_verifier_nbh). An opt-in score for the image / video pipeline (presence is kept as it is).

    v = HandVerifier("verifier.pt", device="cuda", half=True)
    scores = v(img_bgr, boxes)                        # (N,) in [0, 1]
    scores = v(img_bgr, boxes, extra=fah.body.arm_features(boxes, arms, persons))   # head with arm features, body run
    scores = v(img_bgr, boxes, extra=None)                                           # same head, body model not run
"""
import numpy as np
import torch
import torch.nn as nn

BODY_OFF = (0.0, 3.0, 0.0, 0.0, 0.0)  # extra features when the body model did not run (no forearm, distance cap, no person, not run)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class VerifierHead(nn.Module):
    def __init__(self, d_in, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def square_rois(boxes, scale):
    """(N, 4) xyxy -> (N, 4) squares of side scale x the longer box side, same centre."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    c = (b[:, :2] + b[:, 2:]) / 2
    s = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])[:, None] * scale / 2
    return np.concatenate([c - s, c + s], 1)


class HandVerifier:
    def __init__(self, weights="", device="cuda", half=True, backbone="facebook/dinov2-small", scales=(1.2, 2.5), size=224):
        from transformers import Dinov2Model

        ck = torch.load(weights, map_location="cpu", weights_only=False) if weights else {}
        self.backbone_name = ck.get("backbone", backbone)
        self.scales, self.size = tuple(ck.get("scales", scales)), int(ck.get("size", size))
        self.device = torch.device(device)
        self.dtype = torch.float16 if half and self.device.type == "cuda" else torch.float32
        self.net = Dinov2Model.from_pretrained(self.backbone_name).to(self.device, self.dtype).eval()
        self.head = None
        self.n_extra = int(ck.get("n_extra", 0))
        self.thresh = ck.get("thresh")
        if "head" in ck:
            self.head = VerifierHead(ck["d_in"], ck.get("hidden", 256)).to(self.device).eval()
            self.head.load_state_dict(ck["head"])
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def features(self, img_bgr, boxes, batch=64, frame=None, joint=False):
        """(N, 2 * hidden * len(scales)) float32 features of the boxes."""
        from torchvision.ops import roi_align

        n = len(boxes)
        if n == 0:
            return torch.zeros((0, 2 * self.net.config.hidden_size * len(self.scales)), device=self.device)
        if frame is not None:
            img = frame[:, [2, 1, 0]] / 255.0
        else:
            img = torch.from_numpy(np.ascontiguousarray(img_bgr[:, :, ::-1])).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if joint:
            r = torch.cat([torch.from_numpy(square_rois(boxes, s)).to(self.device) for s in self.scales])
            crops = roi_align(img, [r], output_size=(self.size, self.size), spatial_scale=1.0, sampling_ratio=2, aligned=True)
            h = self.net(pixel_values=((crops - self.mean) / self.std).to(self.dtype)).last_hidden_state.float()
            f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
            return torch.cat(f.split(n), 1)
        out = []
        for s in self.scales:
            r = torch.from_numpy(square_rois(boxes, s)).to(self.device)
            crops = roi_align(img, [r], output_size=(self.size, self.size), spatial_scale=1.0, sampling_ratio=2, aligned=True)
            crops = ((crops - self.mean) / self.std).to(self.dtype)
            feats = []
            for i in range(0, n, batch):
                h = self.net(pixel_values=crops[i:i + batch]).last_hidden_state.float()
                feats.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
            out.append(torch.cat(feats))
        return torch.cat(out, 1)

    @torch.inference_mode()
    def __call__(self, img_bgr, boxes, extra=None, frame=None, joint=False):
        if len(boxes) == 0:
            return np.zeros(0, np.float32)
        f = self.features(img_bgr, boxes, frame=frame, joint=joint)
        if self.n_extra:  # arm features (+ body-run indicator 1) when the body model ran; extra None: body-off encoding
            if extra is None:
                e = np.tile(np.asarray(BODY_OFF[:self.n_extra], np.float32), (len(boxes), 1))
            else:
                e = np.asarray(extra, np.float32).reshape(len(boxes), -1)
                if e.shape[1] == self.n_extra - 1:
                    e = np.concatenate([e, np.ones((len(e), 1), np.float32)], 1)
            f = torch.cat([f, torch.from_numpy(e).to(f.device, f.dtype)], 1)
        return torch.sigmoid(self.head(f)).cpu().numpy().astype(np.float32)
