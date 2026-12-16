# damage-spotter

**Building damage from before and after satellite images, in your browser.** Upload a before and an after image of the same place and every building is coloured by its likely damage after a natural disaster: no damage, minor damage, major damage or destroyed. A lead to check, not a damage assessment.

**Try it:** [huggingface.co/spaces/Ghongha007/damage-spotter](https://huggingface.co/spaces/Ghongha007/damage-spotter), or in [Gelert](https://gelert.osintjourno.com) with OSINT JOURNO's other tools.

![The Palu example: before, after, and the after image with buildings coloured by likely damage](examples/preview.jpg)

## What it does

- Compares the two images with an AI model trained on [xBD](https://arxiv.org/abs/1911.09296) and colours each building pixel by damage level.
- Gives the share of building area at each level, and lists every building patch with its level, how much of it agreed, the model's confidence, area, box and centre.
- Downloads: the map (PNG), buildings (CSV, JSON), and positions of damaged buildings for [osint-visuals](https://github.com/Ghongha007/osint-visuals).
- Three examples from xBD's test split (Palu tsunami, Santa Rosa wildfire, Hurricane Matthew), each shown next to xBD's own building labels.

**Your images stay on your computer.** The model (26 MB) runs in the browser tab with ONNX Runtime Web. Nothing is uploaded.

## How well it works

On xBD's official test split (933 image pairs), with the xView2 challenge formula: **0.754** overall (the challenge winner's best single model 0.789, its 12-model ensemble 0.804). Finding buildings 0.865. Damage levels (F1): no damage 0.889, minor 0.512, major 0.726, destroyed 0.823. The 8-bit model used in the browser scores within 0.006 of the full model. Details: [model card](model/README.md).

**On a disaster it never saw**, the Eaton fire in Los Angeles (January 2025), checked against CAL FIRE's inspections of 3,633 structures in Altadena: where it found a building it told destroyed from undamaged correctly 97% of the time, with 15 of 1,729 undamaged structures wrongly marked destroyed. It found no building at 25% of destroyed and 20% of undamaged structures, and called partly damaged ones undamaged. A wildfire is the easiest case. Script, numbers and picture: [`real-world/`](real-world/).

## Limits

- **Natural disasters only.** Trained on hurricanes, floods, wildfires, earthquakes, tsunamis, volcanic eruptions and tornadoes. It has never seen conflict damage: don't use it for war.
- **A new disaster will score lower** than the numbers above, because xBD's test images come from the same disasters as training. Minor and major damage are the least reliable levels.
- **The two images must be aligned** and taken from similar angles. Misalignment, very different viewing angles or seasons produce false damage. In mountains, two images from different angles can be several metres apart in some places and not others: no single shift lines them up, and standing buildings there get marked destroyed.
- **It colours pixels, not buildings.** Where buildings touch, several merge into one patch, so patch counts are too low in dense areas. Use the area shares and the map.
- Works best at about 0.3 to 0.8 m per pixel. Free 10 m imagery (Sentinel-2) is far too coarse.
- **Image size:** big images are shrunk to at most 4,096 px on the long side, never refused. The Scan size menu (Small 1,024, Medium 2,048, Large 4,096 px) helps with enlarged images such as press images, where a house is hundreds of pixels across: a smaller scan brings buildings closer to the size the model knows.

## Files

- `real-world/`: the Eaton fire test (script, results, picture; imagery Maxar CC BY-NC 4.0, inspections CAL FIRE)
- `index.html`, `app.js`, `damage.js` (tiling, stitching, buildings, exports), `labels.js` (classes, model address, scores), `style.css`
- `examples/`: three xBD test pairs (Maxar imagery, CC BY-NC 4.0)
- `model/`: model card, results, validation history, int8 check
- `training/`: the Kaggle scripts (`01_train_xbd.py` trains, `02_check_int8.py` makes and checks the browser model)
- `tests/`: `node tests/damage.test.js`; `tests/run.html` runs the real page on an example (serve with `python3 tests/serve.py`)

## Licences and credits

Code: MIT. Model: [Ghongha007/damage-spotter-siamunet](https://huggingface.co/Ghongha007/damage-spotter-siamunet), CC BY-NC-SA 4.0, **non-commercial use only**. Example images: Maxar Open Data Program via xBD, CC BY-NC 4.0.

xBD: Ritwik Gupta, Bryce Goodman, Nirav Patel, Richard Hosfelt, Sandra Sajeev, Eric Heim, Jigar Doshi, Keane Lucas, Howie Choset, Matthew Gaston. Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery. The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, 2019, pp. 10-17.

Made by [OSINT JOURNO](https://github.com/OSINT-JOURNO) · [Instagram](https://www.instagram.com/osint_journo/) · [Substack](https://osintjourno.substack.com)
