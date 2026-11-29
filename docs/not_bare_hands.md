# Not-bare-hands options

Opt-in options for hands in gloves, hands holding tools, and far hands in video and world mode. All are off by
default, and with them off the outputs match the release frame for frame. The detector and pose weights are
unchanged. Pass the options as keyword arguments, e.g. `fah.load("fah", mode="video", **options)`.

| option | what it does |
|---|---|
| `vd_low=0.01, vd_hits=2, vd_relax=0.1, vd_weak=0.3, vd_low_sep=1.5, vd_min_px=24` | keep weak detections that continue a confirmed hand track |
| `refiner_fill_guard=True` | the video smoother fills a missed frame only if the filled hand stays within 5 cm of the last real hand |
| `out_min_px=24` | drop output boxes whose longer side is under 24 px |
| `body_pose=True` (+ `body_*`) | use body keypoints (RT-DETR + ViTPose from Hugging Face) to recover occluded or blurred hands at the arm |
| `verifier=<weights>/shared/hand_verifier.pt` | second-stage check that a box is a worn hand, not an empty glove (DINOv2-S features + a small head; the threshold is stored in the checkpoint) |
| `body_gpu_pre`, `body_lazy`, `verifier_fast`, `verifier_track` | faster body and verifier paths (near-identical outputs on our benchmarks) |
| `vcam=0.25` | virtual camera for far, small hands outside the crop range seen in metric training |
| `FAH(..., fab_anchor=FABAnchor(source))` | place far hands at the wrist depth of the [FAB](https://github.com/noahcao/FAB) body model (`fah/fab_anchor.py`) |

On CORE4D egocentric video (12 clips, hands of 24 px and up), track rules + fill guard + `out_min_px` raise
recall / precision from 0.846 / 0.877 to 0.864 / 0.892 at 1.05x the release's time per frame (1080p).
Adding the verifier gives 0.864 / 0.895 (1.14x), and adding body pose as well gives 0.871 / 0.888 (1.81x).
With the verifier configurations, HOT3D bare-hand recall stays at 0.998, and the full set leaves 3D error unchanged
(10.3 mm MPJPE).
On CMU Panoptic far hands, `vcam` lowers wrist error from 374 to 227 mm (2x downscaled views), and the FAB anchor
lowers it to about 130 mm at every hand size. On CORE4D third-person views, the FAB anchor lowers it from 499 to 100 mm.

New evaluation data and tools: the [not-bare-hands benchmark](datasets/not_bare_hands_v2/README.md) (gloved, unworn,
tool and device hands; annotations and image recipes only) and `bench/video_recall.py`, `bench/det_eval.py`,
`bench/hot3d_3d.py`, `bench/far3p.py`.
