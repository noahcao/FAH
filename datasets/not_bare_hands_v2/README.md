# not_bare_hands (v2): v1 plus hands with tools, devices and prostheses

v2 is [v1](../not_bare_hands/README.md) with a new tech / tool part. It has 423 images with 751 scored hands; 349 images
are fully annotated. The 257 v1 images are unchanged: same annotations, same `images.jsonl` records.

| subset | images | content |
|---|---|---|
| `gloved` | 211 | v1: hands in gloves or mitts |
| `unworn` | 46 | v1: gloves and mitts that nobody wears (fully annotated, no hands) |
| `tech` | 146 | hands with a device, tool or prosthesis (287 scored hands, 10 images partial) |
| `tech_neg` | 20 | devices with no hand: data / sensor gloves, VR controllers, exoskeletons, grabbers, robot and prosthetic hands, power tools. Fully annotated with no hands, so every detection is a false positive. |

Tech hands by covering: grabber 41 (reachers, litter pickers), teleop 40 (teleoperation masters, joysticks,
manipulator handles), prosthetic 36, vr 35 (VR controllers), power_tool 34 (power tools in gloved hands), mocap 31
(data / mocap gloves), exo 31 (hand and arm exoskeletons), haptic 12, sensor 11, spacesuit 5, glovebox 4, thin 3,
bandage 2, gripper 2. Tech images with hands: prosthetic 25, teleop 20, exo 17, mocap 16, power_tool 16, vr 16,
grabber 14, haptic 7, sensor 6, spacesuit 3, glovebox 2, bandage 2, thin 1, gripper 1. The set is for testing only.

## Images

Fetch the images with `python datasets/fetch_images.py --set datasets/not_bare_hands_v2 --out $DATA_ROOT/not_bare_hands_v2 --oi_downloader downloader.py`
(prerequisite: see [../README.md](../README.md)). `images.jsonl` gives the licence, author, title, page URL, SHA-256 and
download recipe of every image.

| source | images | licence (per image in `images.jsonl`) | where the file comes from |
|---|---|---|---|
| Open Images V7 val / test | 138 | CC BY 2.0 | v1 |
| Openverse | 196 (v1 119, tech 77) | CC BY 2.0 / 4.0, CC BY-SA 2.0 / 4.0, CC0, Public Domain Mark | the file at `url`, byte for byte |
| Wikimedia Commons | 89 (tech) | public domain 32, CC BY 2.0 19, CC BY-SA 4.0 19, CC BY-SA 2.0 6, CC BY-SA 3.0 5, CC BY 4.0 4, CC0 3, CC BY 3.0 1 | `get` = `{"commons": "File:...", "width": 1280, "jpeg": 95, "max_side": 1280}`: the Commons thumbnail 1280 px wide (the original if it is narrower), resized to a longest side of 1280 px (cv2 `INTER_AREA`) and saved as JPEG q95 |

Tech licences (166 images): CC BY 2.0 63, public domain 32, CC BY-SA 2.0 28, CC BY-SA 4.0 19, CC0 10, CC BY-SA 3.0 5,
CC BY 4.0 5, Public Domain Mark 3, CC BY 3.0 1. Most public-domain Commons files are US government works (NASA,
DOE, DARPA, FDA, US military) or old photos.

For 20 Commons images the 1280 px thumbnail is taller than 1280 px and has to be resized. The resize can differ
slightly between OpenCV versions, so these images may come back `size_only`: same size and content, different bytes.
A test fetch on 2026-11-25 gave 2 `exact` and 1 `size_only` out of 3 Commons images.

The tech images were found by hand with Openverse and Commons searches for data / VR / haptic gloves, controllers,
exoskeletons, grabbers, teleoperation, power tools and prostheses. They were checked against v1 by Flickr id and
perceptual hash. No public UMI-style gripper photo with a hand was found.

## Labels

Same format and fields as v1 (`box`, `det_status`, `box_from`, `side_label`, `tags.covering`; see the v1 README).
v2 adds these rules for the tech part:

- The box is the visible hand extent including what is worn on it (data glove, hand exoskeleton), up to the wrist,
  not the forearm.
- A prosthesis counts as the hand. The box covers the prosthetic hand or terminal device (hook, gripper) up to the
  wrist unit, without the socket.
- A hand that holds or operates the device (VR controller, teleoperation handle, grabber, power tool) is scored under
  that covering, even when it is bare. Other bare hands in a tech image (bystanders, the natural hand of a prosthesis
  user) were marked as ignore regions where a candidate covered them. Unworn prostheses, robot hands and empty gloves
  are not labelled, so a detection on them is a false positive.
- `tags.covering` is set per image. One Commons image that was picked under the wrong label was relabelled
  (`grabber` -> `spacesuit`), and one `glovebox` image with nitrile gloves became `thin`.

Tech boxes: SAM 3 mask cut at the wrist for 250, candidate box for 8, mask for 3, reviewer box for 26. Handedness is
set for 53 tech hands. There are 96 ignore regions in the tech images.

## Scoring

```bash
python -m bench.nbh.detect det --ann $DATA_ROOT/not_bare_hands_v2/annotations.json --img_root $DATA_ROOT/not_bare_hands_v2 --out nbh2_det.json
python -m bench.nbh.detect pipe --ann $DATA_ROOT/not_bare_hands_v2/annotations.json --img_root $DATA_ROOT/not_bare_hands_v2 --out nbh2_pipe.json
python -m bench.det_eval --ann $DATA_ROOT/not_bare_hands_v2/annotations.json --dets nbh2_det.json
```

Baseline, 2026-11-25 (released `shared/detector.pt` at 640 px; FAH-L image pipeline). Recall, handedness and FP / img on `gloved`
and `unworn` are the same as in v1 (`unworn` FP / img@0.05: detector 0.76, pipeline 0.67). AP here is per subset, so
it differs from v1's AP over all v1 images.

| | subset | max recall | recall@0.05 | recall@0.3 | AP | handedness | FP / img@0.05 |
|---|---|---|---|---|---|---|---|
| detector (conf >= 0.01) | tech | 0.854 | 0.794 | 0.697 | 0.807 | 0.976 | 0.54 |
| | tech_neg | | | | | | 0.15 |
| | gloved | 0.759 | 0.677 | 0.562 | 0.704 | 0.788 | 0.51 |
| FAH pipeline | tech | 0.777 | 0.777 | 0.767 | 0.763 | 0.972 | 0.32 |
| | tech_neg | | | | | | 0.05 |
| | gloved | 0.657 | 0.657 | 0.625 | 0.637 | 0.869 | 0.35 |

The weakest tech coverings for the pipeline are spacesuit (0.40, 5 hands), power_tool (0.62), prosthetic (0.64) and
mocap (0.68). VR (0.91) and grabber (0.90) are the strongest. Most labels come from candidates found by SAM 3, our
detector or FAH-L, so recall here may be optimistic, more so on the tech part.

## Licence

Our labels: see [../LICENSE.md](../LICENSE.md). The images keep their own licences, and we do not redistribute them.
Credit each author with a link to the licence and to the photo or file page (`author`, `license_url`, `page` in
`images.jsonl`). For Commons files, the licence and author are on the file page.
