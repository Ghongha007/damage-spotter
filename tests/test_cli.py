"""Tests for the command-line damage-spotter: the same maths as damage.js, the alignment check, and one full scan of
the Palu example (which must match the browser page: 28/0/9/63%, 120 patches). Run: python3 -m unittest tests/test_cli.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from damage_spotter import align, cli, core  # noqa: E402

EX = ROOT / "examples"
LOCAL_MODEL = ROOT / "tests" / "local" / "damage_int8.onnx"


class Maths(unittest.TestCase):
    def test_every_pixel_written_once(self):
        for W, H in [(1024, 1024), (1500, 700), (3000, 2100), (500, 300), (4097, 1025)]:
            cover = np.zeros((H, W), np.int32)
            for t in core.tiles(W, H):
                cover[t["wy0"]:t["wy1"], t["wx0"]:t["wx1"]] += 1
                self.assertTrue(t["wx0"] >= t["x"] and t["wx1"] <= t["x"] + t["w"])
            self.assertTrue((cover == 1).all(), (W, H))

    def test_work_scale(self):
        self.assertEqual(core.work_scale(1024, 1024, 0.5), (1.0, False))
        self.assertEqual(core.work_scale(1000, 800, 0.3)[0], 0.6)
        self.assertEqual(core.work_scale(9655, 5930, None, 2048)[0], 2048 / 9655)
        self.assertEqual(core.work_scale(9655, 5930, None, "auto", 4096), (4096 / 9655, True))
        self.assertEqual(core.work_scale(9655, 5930, None), (1.0, False))      # no limit by default

    def test_buildings_ties_go_to_worse(self):
        cls = np.zeros((10, 10), np.uint8)
        cls[1:3, 1:6] = 1
        cls[3:5, 1:6] = 4      # 10 no damage + 10 destroyed, touching: one patch, destroyed
        cls[7:9, 7:9] = 2      # 4 px: under min_px
        lst, _ = core.buildings(cls, np.full((10, 10), 200, np.uint8), min_px=5)
        self.assertEqual(len(lst), 1)
        self.assertEqual(lst[0]["c"], 4)
        self.assertEqual(lst[0]["area"], 20)
        self.assertAlmostEqual(lst[0]["cx"], 3.5)


class Alignment(unittest.TestCase):
    def setUp(self):
        self.pre = np.asarray(Image.open(EX / "palu-tsunami_00000181_pre.jpg").convert("RGB"))
        self.post = np.asarray(Image.open(EX / "palu-tsunami_00000181_post.jpg").convert("RGB"))

    def test_real_pair_lines_up(self):
        self.assertEqual(align.check(self.pre, self.post, 0.5)["verdict"], "lined up")

    def test_shift_found_and_undone(self):
        moved = align.shift(self.post, 20, -15)
        self.assertEqual(align.check(self.pre, moved, 0.5)["verdict"], "not lined up")
        dx, dy, z = align.global_shift(self.pre, moved)
        self.assertGreater(z, 3.5)
        self.assertEqual(align.check(self.pre, align.shift(moved, dx, dy), 0.5)["verdict"], "lined up")


@unittest.skipUnless(LOCAL_MODEL.exists() or os.environ.get("DS_DOWNLOAD"),
                     "needs tests/local/damage_int8.onnx (or DS_DOWNLOAD=1 to download the model)")
class FullScan(unittest.TestCase):
    def test_palu_matches_the_page(self):
        with tempfile.TemporaryDirectory() as d:
            args = [str(EX / "palu-tsunami_00000181_pre.jpg"), str(EX / "palu-tsunami_00000181_post.jpg"), "--out", d, "-q"]
            if LOCAL_MODEL.exists():
                args += ["--model", str(LOCAL_MODEL)]
            self.assertEqual(cli.main(args), 0)
            import json
            r = json.loads((Path(d) / "palu-tsunami_00000181_post.json").read_text())
            sh = r["building_area_share"]
            self.assertEqual([round(sh[k] * 100) for k in ("no damage", "minor damage", "major damage", "destroyed")], [28, 0, 9, 63])
            self.assertEqual(sum(r["building_patches"].values()), 120)
            for f in ("png", "csv", "json"):
                self.assertTrue(Path(r["files"][f]).exists())


class Pairing(unittest.TestCase):
    def test_folder_pairs(self):
        found = cli.pairs_in(EX)
        self.assertEqual(len(found), 3)
        for pre, posts, _ in found:
            self.assertIn("_pre", pre)
            self.assertIn("_post", posts[0])


if __name__ == "__main__":
    unittest.main()
