# not_bare_hands (v1): hands in gloves, mitts and other coverings

This is a detection benchmark for hands that are not bare. It has 257 images with 464 scored hands; 193 images are
fully annotated.

| subset | images | content |
|---|---|---|
| `gloved` | 211 | hands in gloves or mitts: sport (baseball / softball mitts, batting, boxing, goalkeeper, hockey, cricket, cycling, ski), work (leather, welding, rubber, cut-resistant), thin (nitrile / latex), winter (knit, fleece, mittens), fashion (opera, leather, fingerless), costume, tech (data / VR gloves) |
| `unworn` | 46 | gloves and mitts that nobody wears (flat on tables, on snow, hanging up). These are fully annotated with no hands (one image has a small hand at the edge, marked ignore), so every detection is a false positive. |

Scored hands by covering: sport 218, work 68, thin 64, winter 55, fashion 39, costume 8, rubber 7, tech 5. The set is
for testing only.

## Images

Fetch the images with `python datasets/fetch_images.py --set datasets/not_bare_hands --out $DATA_ROOT/not_bare_hands --oi_downloader downloader.py`
(prerequisite: see [../README.md](../README.md)). `images.jsonl` gives the licence, author, title, page URL, SHA-256 and
download recipe of every image.

| source | images | licence (per image in `images.jsonl`) | where the file comes from |
|---|---|---|---|
| Open Images V7 val / test | 138 | CC BY 2.0 (Flickr photos) | the Open Images copy (`open_images_id`, or the same file from the public `open-images-dataset` S3 bucket). Fallbacks: the 1024 px Flickr copy, then the Flickr original re-encoded (JPEG q95, same size) |
| Openverse | 119 | CC BY 2.0 / 4.0, CC BY-SA 2.0 / 4.0, CC0, Public Domain Mark | the file at `url` (Flickr 1024 px copy, or the Wikimedia / provider file), byte for byte |

On 2026-11-24 we re-fetched every image without the Open Images downloader. 252 images came back `exact` and 4
`same_pixels`. One Wikimedia file was refused with HTTP 429 (rate limit); rerun the fetch later for it.

Images were found by searching Open Images (Glove / Baseball glove boxes) and Openverse with glove, mitt and covering
queries. They were picked by hand. Two pairs were the same photo in both sources, and only the Open Images copy was
kept.

## Labels

`annotations.json` uses the bench2d format ([shadow_v1](../shadow_v1/README.md)). Each hand also has:

- `box`: the visible extent of the hand with its covering, up to the wrist (x1 y1 x2 y2). This is what
  `bench.det_eval` scores.
- `det_status`: `scored` or `ignore`.
- `box_from`: `mask_cut`, `mask`, `cand` or `manual`.
- `side_label`: `reviewed`, `fah` or `unknown`.
- `tags.covering`.

How the labels were made (`bench/nbh/`):

1. `candidates.py` merged candidate boxes from three sources: SAM 3 instances for the prompts "hand", "gloved hand"
   and "glove"; the released detector at confidence >= 0.02; and the FAH pipeline. FAH-L was then box-prompted on
   every candidate with both handedness hypotheses.
2. A reviewer accepted, rejected or added hands on the review sheets (`review.py`). The reviewer gave the side only when
   it was clear (`is_right` is null otherwise) and marked an image as partial when some hands were not labelled
   (`fully_annotated` false).
3. `assemble.py` made each box from the candidate's SAM 3 mask, cut at the wrist along FAH-L's wrist -> middle-MCP axis
   (437 hands). Otherwise it used the candidate box (22), or the reviewer's box (3) for hands no candidate covered.

`kp2d` are FAH-L's proposals for the chosen side and were not reviewed (`status` `needs_label`). So v1 does not score
pose: `bench.custom_eval` treats these hands as ignore regions. Handedness is scored only where `is_right` is set
(139 hands). The candidates come from SAM 3, our detector and FAH-L, so a hand that none of them found could be
missed. The reviewer added the ones they saw.

## Scoring

```bash
python -m bench.nbh.detect det --ann $DATA_ROOT/not_bare_hands/annotations.json --img_root $DATA_ROOT/not_bare_hands --out nbh_det.json
python -m bench.nbh.detect pipe --ann $DATA_ROOT/not_bare_hands/annotations.json --img_root $DATA_ROOT/not_bare_hands --out nbh_pipe.json
python -m bench.det_eval --ann $DATA_ROOT/not_bare_hands/annotations.json --dets nbh_det.json
```

`det_eval` reports recall at fixed confidences, AP, and false positives per image on the fully annotated images, by
subset, covering and hand size. A match needs IoU >= 0.5.

Baseline, 2026-11-24 (released `shared/detector.pt` at 640 px; FAH-L image pipeline):

| | max recall | recall@0.05 | recall@0.3 | AP | handedness | FP / img@0.05, gloved | FP / img@0.05, unworn |
|---|---|---|---|---|---|---|---|
| detector (conf >= 0.01) | 0.759 | 0.677 | 0.562 | 0.673 | 0.788 | 0.51 | 0.76 |
| FAH pipeline | 0.657 | 0.657 | 0.625 | 0.613 | 0.869 | 0.35 | 0.67 |

The weakest coverings are winter (pipeline recall 0.53) and sport (0.64). Large hands (> 96 px) are missed more often
than mid-sized ones (0.59 vs 0.75).

## Licence

Our labels: see [../LICENSE.md](../LICENSE.md). The images keep their own licences, and we do not redistribute them.
For the Open Images and CC licence terms, see [shadow_v1/README.md](../shadow_v1/README.md). Credit each author with
a link to the licence and to the photo page (`author`, `license_url`, `page` in `images.jsonl`).
