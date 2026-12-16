---
license: cc-by-nc-sa-4.0
library_name: onnx
pipeline_tag: image-segmentation
tags:
- image-segmentation
- change-detection
- remote-sensing
- satellite-imagery
- disaster-response
- building-damage
- xbd
- xview2
- osint
- onnx
datasets:
- xBD
---

# damage-spotter-siamunet

A model that compares a **before** and an **after** satellite image of the same place and labels every pixel as background or a building with one of xBD's four damage levels: no damage, minor damage, major damage, destroyed. It was built and trained by [OSINT JOURNO](https://huggingface.co/OSINT-JOURNO) on [xBD](https://arxiv.org/abs/1911.09296), following the design of the xView2 challenge winners, and is exported to ONNX with its convolution weights quantised to 8 bits (25.7 MB).

**Non-commercial use only** (CC BY-NC-SA 4.0), because xBD and its Maxar imagery are licensed for non-commercial use.

**Try it in your browser:** [huggingface.co/spaces/Ghongha007/damage-spotter](https://huggingface.co/spaces/Ghongha007/damage-spotter) (the model runs in the visitor's browser; images are not uploaded). Code and training scripts: [github.com/Ghongha007/damage-spotter](https://github.com/Ghongha007/damage-spotter).

## Results

xView2 challenge formula: score = 0.3 × building F1 + 0.7 × harmonic mean of the four damage-level F1s, with damage scored on true building pixels. Buildings labelled "un-classified" are ignored.

| Split | Pairs | Score | Building F1 | Damage F1 | No damage | Minor | Major | Destroyed |
|---|---|---|---|---|---|---|---|---|
| Official test (full-precision model) | 933 | **0.754** | 0.865 | 0.706 | 0.889 | 0.512 | 0.726 | 0.823 |
| Official hold (full-precision model) | 933 | 0.764 | 0.865 | 0.722 | 0.878 | 0.559 | 0.720 | 0.816 |
| Test sample, full-precision ONNX | 150 | 0.743 | 0.865 | 0.691 | 0.879 | 0.464 | 0.803 | 0.802 |
| **Test sample, int8 ONNX (`damage_int8.onnx`)** | 150 | **0.738** | 0.864 | 0.684 | 0.876 | 0.454 | 0.798 | 0.797 |

The int8 model gives the same class as the full-precision model on 99.8% of pixels of the 150-pair sample. For reference, with the same formula on the test split, the xView2 winner scored 0.804 with a 12-model ensemble, and its best single model (also ResNet-34) 0.789.

**Read these numbers with care.** xBD's test and hold splits come from the same disasters as its training splits, so a new disaster will score lower (see the real-world test below); published tests on unseen disasters found minor-damage F1 about 20% lower and major-damage about 50% lower. Minor damage is the weakest level for every model on this dataset.

## Real-world test: Eaton fire, Los Angeles, 2025

A disaster the model had never seen, run exactly as the browser page runs it (0.5 m per pixel, 1024-pixel tiles).

- **Images:** Maxar Open Data Program (CC BY-NC 4.0), WorldView-3. Before: 1 January 2025 (24° off-nadir). After: 14 January 2025 (10° off-nadir), so roofs lean differently in the two.
- **Area:** 3 × 2 km of central Altadena.
- **Truth:** CAL FIRE's damage inspections (DINS, Eaton fire public view): 3,633 inspected structures in the area. The model's level within 5 m of each inspection point is compared with the inspectors' level.

| Inspectors said | Model: destroyed or major | Model: no damage | Model: no building found |
|---|---|---|---|
| Destroyed (1,718) | **1,218 (71%)** | 67 (4%) | 433 (25%) |
| No damage (1,729) | 15 (1%) | **1,370 (79%)** | 344 (20%) |

Among structures it found, destroyed against undamaged was right 96.9% of the time (precision 0.988, recall 0.948). It found no building at a quarter of destroyed structures (many burned to the foundation) and a fifth of undamaged ones (often under trees). Of 186 partly damaged structures (affected, minor, major), it called almost all undamaged and never said "minor". A wildfire is the easiest case for this model; hurricanes and floods, with more partial damage, will be harder. Script and numbers: `real-world/` in the [code repository](https://github.com/Ghongha007/damage-spotter/tree/main/real-world).

![Eaton fire, Altadena: before (left) and after with the model's levels, with CAL FIRE's inspections as rings: white destroyed, black undamaged, blue partly damaged](eaton-check.jpg)

## Examples

In the browser tool, on three xBD test pairs (not used in training), compared with xBD's own building labels:

- Palu, Indonesia, 2018 tsunami: 63% of building area destroyed, 9% major damage, 28% no damage (xBD: 357 destroyed, 35 major, 198 undamaged buildings).
- Santa Rosa, California, 2017 wildfire: 88% destroyed, 12% no damage (xBD: 170 destroyed, 1 major, 24 undamaged).
- Hurricane Matthew, 2016: 95% minor damage (xBD: 519 minor, 10 major, 14 destroyed, 1 undamaged).

## Input and output

- Inputs `pre` and `post`: float32 `[1, 3, H, W]`, RGB, values divided by 255 (ImageNet normalisation is inside the model). H and W must be divisible by 32; pad with zeros if needed. The two images must be aligned.
- Output `logits`: `[1, 5, H, W]`, classes in this order: background, no damage, minor damage, major damage, destroyed (`config.json`). Take the arg-max per pixel.
- xBD images are 1024 × 1024 at about 0.5 m per pixel. Scored whole at 1024 px; trained on 512 px crops. For other resolutions, resize so buildings appear at about 0.5 m per pixel. Larger images can be cut into overlapping tiles.

## Model and training

- Siamese U-Net: one ResNet-34 encoder (torchvision ImageNet weights) shared by both images; at each of five scales the before features, the after features and their difference are joined and mixed by a 1 × 1 convolution; a U-Net decoder with nearest-neighbour upsampling; 25.5 M parameters.
- Data: xBD tier1 + tier3 (9,168 pairs) for training; 300 pairs of the official hold split for choosing the checkpoint; final scores on the full test and hold splits.
- 40 epochs on Kaggle (2 × T4, about 11 minutes per epoch), 512 px random crops (half of them centred on damage), batch 16, AdamW (lr 3e-4, cosine with warm-up), mixed precision. Pairs containing minor or major damage shown twice per epoch. Augmentation: 90° rotations and flips applied to both images, a random shift of the after image by up to 4 px, independent brightness and contrast changes. Loss: class-weighted cross-entropy (0.5, 1, 3, 3, 2) plus Dice for buildings and for each damage level.
- The run stopped once (out of memory, epoch 26) and was resumed from its checkpoint. Validation history: `validation-history.md`. Export and int8 check: `int8_check.json`. Scripts in the GitHub repository.

## Intended use and limits

A lead for open-source researchers and journalists after a natural disaster: which buildings in a pair of images look damaged, to check. It is not a damage assessment. It was trained on natural disasters only (hurricanes, floods, wildfires, earthquakes, tsunamis, volcanic eruptions, tornadoes) and has never seen conflict damage: do not use it for war damage. It misses damage the camera can't see from above, mixes up neighbouring levels (most of all minor and major), and produces false damage where the two images are misaligned, taken from very different angles, or in different seasons. xBD's authors say its scale "is not meant as an authoritative damage assessment rating". Do not use it as the basis for any decision that could harm people.

## Licence and credits

Model weights: CC BY-NC-SA 4.0 (non-commercial; share alike), as derived from xBD.

Training data: xBD. Ritwik Gupta, Bryce Goodman, Nirav Patel, Richard Hosfelt, Sandra Sajeev, Eric Heim, Jigar Doshi, Keane Lucas, Howie Choset, Matthew Gaston. Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery. The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, 2019, pp. 10-17. Full release: arXiv:1911.09296. Licence CC BY-NC-SA 4.0; imagery from the Maxar Open Data Program, CC BY-NC 4.0.

Encoder initialised from torchvision's ResNet-34 ImageNet weights.
