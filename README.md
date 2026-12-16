# damage-spotter

**Building damage from before and after satellite images, in your browser or on the command line.** Upload a before and an after image of the same place and every building is coloured by its likely damage after a natural disaster: no damage, minor damage, major damage or destroyed. A lead to check, not a damage assessment.

**Try it:** [huggingface.co/spaces/Ghongha007/damage-spotter](https://huggingface.co/spaces/Ghongha007/damage-spotter), or in [Gelert](https://gelert.osintjourno.com) with OSINT JOURNO's other tools.

![The Palu example: before, after, and the after image with buildings coloured by likely damage](examples/preview.jpg)

## What it does

- Compares the two images with an AI model trained on [xBD](https://arxiv.org/abs/1911.09296) and colours each building pixel by damage level.
- Gives the share of building area at each level, and lists every building patch with its level, how much of it agreed, the model's confidence, area, box and centre.
- Downloads: the map (PNG), buildings (CSV, JSON), and positions of damaged buildings for [osint-visuals](https://github.com/Ghongha007/osint-visuals).
- Three examples from xBD's test split (Palu tsunami, Santa Rosa wildfire, Hurricane Matthew), each shown next to xBD's own building labels.

**Your images stay on your computer.** The model (26 MB) runs in the browser tab with ONNX Runtime Web. Nothing is uploaded.

## On the command line

The same model and the same judgements as the page (the Palu example gives the same 28/0/9/63% and 120 patches), with what a browser tab can't do:

- **No size limit**, and every processor core: about 3 to 4 times faster than the page.
- **GeoTIFFs**, as files or `https://` links such as Maxar's open data: reads only the area you ask for (`--bbox`), puts the after image on the before image's map grid, reads the resolution itself, and gives every building a longitude and latitude (GeoJSON, for QGIS or Google Earth).
- **Several after images against one before** (dates, satellites), **a folder of pairs** (`--batch`) or a CSV list (`--pairs`), with one `summary.csv` for all.
- **An alignment check on every scan**: it measures how far apart the two images are across the picture and warns when standing buildings may be marked destroyed. `--align` moves the after image to line up first, when one shift fits the whole image.
- **Scan sizes compared** (`--sizes 1024,2048,4096`): for enlarged images such as press images, it scans at each size and reports how much the results agree. If they disagree a lot, it says so.

```
pip install "damage-spotter[geo] @ git+https://github.com/Ghongha007/damage-spotter"
damage-spotter before.jpg after.jpg
damage-spotter before.jpg after.jpg --sizes 1024,2048 --align
damage-spotter before.tif after-day2.tif after-day9.tif
damage-spotter --batch folder/          # pairs named *_pre / *_post, or before / after
damage-spotter PRE.tif POST.tif --bbox=-118.135,34.176,-118.129,34.181
```

Results go to `damage-spotter-out/`: for each scan the map (`.png`), buildings (`.csv`, `.json`, and `.geojson` for GeoTIFFs), plus `summary.csv`. `damage-spotter --help` lists every option. The model (26 MB) is downloaded once from Hugging Face and checked against its SHA-256; your images stay on your computer. `[geo]` adds rasterio for GeoTIFFs; without it, ordinary images work. Python 3.10 or later.

Tested on Maxar's open-data GeoTIFFs of the Eaton fire read straight from the web: two after images (10 and 14 January 2025) gave the same 16% destroyed for a block of Altadena, and where a building centre lay within 12 m of a CAL FIRE inspection point, destroyed or undamaged matched the inspectors on 96% (215 of 223).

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
- `damage_spotter/`: the command line (`core.py` the same maths as `damage.js`, `align.py` the alignment check, `images.py` images and GeoTIFFs, `model.py` the model download, `cli.py`)
- `tests/`: `node tests/damage.test.js`; `python3 -m unittest tests/test_cli.py`; `tests/run.html` runs the real page on an example or your own pair (serve with `python3 tests/serve.py`)

## Licences and credits

Code: MIT. Model: [Ghongha007/damage-spotter-siamunet](https://huggingface.co/Ghongha007/damage-spotter-siamunet), CC BY-NC-SA 4.0, **non-commercial use only**. Example images: Maxar Open Data Program via xBD, CC BY-NC 4.0.

xBD: Ritwik Gupta, Bryce Goodman, Nirav Patel, Richard Hosfelt, Sandra Sajeev, Eric Heim, Jigar Doshi, Keane Lucas, Howie Choset, Matthew Gaston. Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery. The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, 2019, pp. 10-17.

Made by [OSINT JOURNO](https://github.com/OSINT-JOURNO) · [Instagram](https://www.instagram.com/osint_journo/) · [Substack](https://osintjourno.substack.com)
