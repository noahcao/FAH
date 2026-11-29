# FAH: Fast and Accurate Hand Estimation

[Paper (PDF)](https://arxiv.org/pdf/2611.07711) | [Project page][page]

![FAH](docs/assets/teaser_main.jpg)

FAH predicts 2D and 3D hand joints and surface points, then fits MANO, MHR-Hand or both.
Optional heads add part labels and object-contact probabilities. Video mode refines tracks;
world mode adds camera estimation.

FAH-L reaches **4.31 mm HOT3D PA-MPJPE at 65 fps** with mesh fitting on an RTX 4070 Ti SUPER.
FAH-S runs at 101 fps with fitting, or 125 fps without fitting, parts or contact.
See the [project page][page] for results, videos and image credits.

## Updates

**2026-11: hands in gloves, hands holding tools, and far hands.** These are new opt-in options for video and world
mode. All are off by default, and with them off the outputs match the release frame for frame. The detector and
pose weights are unchanged. Pass the options as keyword arguments, e.g. `fah.load("fah", mode="video", **options)`.

| option | what it does |
|---|---|
| `vd_low=0.01, vd_hits=2, vd_relax=0.1, vd_weak=0.3, vd_low_sep=1.5, vd_min_px=24` | keep weak detections that continue a confirmed hand track |
| `refiner_fill_guard=True` | the video smoother fills a missed frame only if the filled hand stays within 5 cm of the last real hand |
| `out_min_px=24` | drop output boxes whose longer side is under 24 px |
| `body_pose=True` (+ `body_*`) | use body keypoints (RT-DETR + ViTPose from Hugging Face) to recover occluded or blurred hands at the arm |
| `verifier=<checkpoint>` | second-stage check that a box is a worn hand, not an empty glove; the checkpoint is released separately |
| `body_gpu_pre`, `body_lazy`, `verifier_fast`, `verifier_track` | faster body and verifier paths (near-identical outputs on our benchmarks) |
| `vcam=0.25` | virtual camera for far, small hands outside the crop range seen in metric training |
| `FAH(..., fab_anchor=FABAnchor(source))` | place far hands at the wrist depth of the [FAB](https://github.com/noahcao/FAB) body model (`fah/fab_anchor.py`) |

On CORE4D egocentric video (12 clips, hands of 24 px and up), track rules + fill guard + `out_min_px` raise
recall / precision from 0.846 / 0.877 to 0.864 / 0.892 at 23.7 fps (25.0 fps without them, L4, 1080p).
Adding the verifier gives 0.864 / 0.895, and adding body pose as well gives 0.871 / 0.888 at 13.8 fps.
With the verifier configurations, HOT3D bare-hand recall stays at 0.998, and the full set leaves 3D error unchanged
(10.3 mm MPJPE).
On CMU Panoptic far hands, `vcam` lowers wrist error from 374 to 227 mm (2x downscaled views), and the FAB anchor
lowers it to about 130 mm at every hand size. On CORE4D third-person views, the FAB anchor lowers it from 499 to 100 mm.

New evaluation data and tools: the [not-bare-hands benchmark](datasets/not_bare_hands_v2/README.md) (gloved, unworn,
tool and device hands; annotations and image recipes only) and `bench/video_recall.py`, `bench/det_eval.py`,
`bench/hot3d_3d.py`, `bench/far3p.py`.

## Install

Python 3.10+ and PyTorch 2.1+ are required. From a clone:

```bash
git clone https://github.com/noahcao/FAH.git
cd FAH
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[trt]"
```

On CPU or Apple silicon, omit the CUDA PyTorch command and install with `pip install -e .`.
For uv, use `uv venv --python 3.11` and `uv pip install` instead.
Inference does not require Ultralytics.

Required files (default root: `~/.cache/fah`, overridden by `$FAH_HOME`):

1. **FAH weights:** download them to `~/.cache/fah/weights`, or set `$FAH_WEIGHTS` / `--weights DIR`.
   ```bash
   hf download noahcao/FAH --exclude "qc/*" --local-dir ~/.cache/fah/weights
   ```
   ```text
   weights/{fah-s,fah-b,fah,fah-h}/{model.pt,config.json,contact.pt,contact_video.pt}
   weights/shared/{detector.pt,mesh_fitter.pt,video_refiner.pt,camera_motion.pt,mhr_fitter.pt}
   ```
   Verify the inference-only download on Linux with:
   ```bash
   (cd ~/.cache/fah/weights && grep -v 'qc/' SHA256SUMS | sha256sum -c -)
   ```
   On macOS, use `shasum -a 256 -c -`. Download without `--exclude "qc/*"` before checking the full
   manifest with `sha256sum -c SHA256SUMS`.

2. **SAM 3D Body config and MHR model:** accept the [SAM licence on Hugging Face](https://huggingface.co/facebook/sam-3d-body-dinov3),
   run `hf auth login`, then:
   ```bash
   python -c "import fah; fah.download_sam3d()"
   ```
   These go to `~/.cache/fah/sam-3d-body-dinov3` (`$FAH_SAM3D` / `--sam3d DIR` to override).
   FAH does not need the SAM 3D Body network checkpoint for inference.
3. **MANO:** register and download from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de), then convert:
   ```bash
   python bench/convert_mano.py mano_v1_2/models ~/.cache/fah/mano
   ```
   Set `$MANO_DIR` / `--mano_dir` for another location.

Optional extras: `trt` (TensorRT runtime), `engine` (engine builds), `coreml` (Apple silicon),
`world` (MoGe-2), `offline` (offline camera dependencies), `train`, `eval`, and `contact` (contact label builders).
World mode also needs [separate camera environments](docs/world.md#requirements).

## Quick start

```bash
cp configs/local.example.json configs/local.json  # edit paths and options once
python scripts/infer.py hand.jpg
python scripts/infer.py clip.mp4
```

Optional outputs, backend and model are selected in `configs/local.json`.
For training, use `python scripts/train.py <stage>`; see [Training](docs/training.md).

```python
import cv2
import fah

model = fah.load("fah", mode="image")
hands = model(cv2.imread("hand.jpg"), K=None)
for hand in hands:
    joints = hand["joints3d"]  # (21, 3), camera frame, metres
```

For video, call `model.reset()` before each clip and process frames in order.
Coordinates are x right, y down, z forward; 2D coordinates are pixels.
Use `fah --help` for options or the [usage and output reference](docs/usage.md) for API keys,
contact thresholds, video rendering and identity tracking.

## Model zoo

| model | `--backbone` (model name) | encoder | crop | HOT3D PA-MPJPE (mm) | fps (RTX 4070 Ti SUPER, TensorRT) |
|---|---|---|---|---|---|
| FAH-S | `s` (`fah-s`) | DINOv3 ViT-S/16 | 320 | 5.25 | 101 |
| FAH-B | `b` (`fah-b`) | DINOv3 ViT-B/16 | 320 | 4.57 | 89 |
| **FAH-L** | `l` (`fah`) | DINOv3 ViT-L/16 | 320 | 4.31 | 65 |
| FAH-H | `h` (`fah-h`) | DINOv3 ViT-H+/16 | 448 | 4.12 | 27 |

FAH-L (`fah`) is the default. The table uses mesh fitting and TensorRT on HOT3D;
parts and contact are off. FPS is the slower of two median-time runs on an RTX 4070 Ti SUPER under WSL2.
FAH-L runs at 54 fps with parts, 49 fps with parts and contact, and 59 fps in video mode.
World mode runs at 29 fps with the causal camera or 7.1 fps offline on four EgoStandard clips;
model loading and decoding are excluded, and causal timing uses runs without host swapping. The causal 29 fps
configuration predicts joints and dense points without mesh fitting, parts or contact; the offline 7.1 fps configuration includes MANO fitting.

FAH uses the SAM 3-mask detector (`shared/detector.pt`).
Tiny hands in collages and tightly crossed hands remain difficult.

## Documentation

| Task | Guide |
|---|---|
| API, outputs, contact and video options | [Usage](docs/usage.md) |
| TensorRT, Core ML and live camera | [Acceleration](docs/acceleration.md) |
| Camera setup and world-space evaluation | [World space](docs/world.md) |
| MANO and MHR-Hand fits | [Parametric hands](docs/mhr_hand.md) |
| Training stages and data mix | [Training](docs/training.md) |
| Contact training and data | [Contact](docs/contact.md), [data](docs/contact_data.md) |
| Benchmarks and timing | [Evaluation](docs/evaluation.md) |
| Release evaluation and figures | [Reproduction](docs/reproduce.md) |
| Evaluation annotations and image builders | [Datasets](datasets/README.md) |
| Real-to-sim study | [Real to sim](docs/real2sim.md) |

## Citation

```bibtex
@misc{cao2026fastaccuratehandestimation,
  title         = {Fast and Accurate Hand Estimation in Pixels, Interaction and World Space},
  author        = {Jinkun Cao},
  year          = {2026},
  eprint        = {2611.07711},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.07711}
}
```

## Licence and notice

- **Code:** [Apache 2.0](LICENSE), except upstream files identified in [NOTICE](NOTICE) and
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **All FAH weights, including the detector, fitted data and exported models:** [WEIGHTS_LICENSE](WEIGHTS_LICENSE),
  for research and non-commercial use. SAM, DINOv3 and detector upstream terms apply to the relevant components;
  the shared licence documents their scope and attribution requirements.
- **External assets:** MANO and downloaded upstream models retain their own licences.
  Dataset images are not redistributed; evaluation labels use [datasets/LICENSE.md](datasets/LICENSE.md).

[page]: https://noahcao.github.io/FAH/
[page-videos]: https://noahcao.github.io/FAH/#test-videos
