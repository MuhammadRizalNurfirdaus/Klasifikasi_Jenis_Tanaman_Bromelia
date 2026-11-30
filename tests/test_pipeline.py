"""Pengujian pipeline data main.ipynb dengan data tiruan (Fase 1 PRD)."""
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
    import pandas as pd
    import yaml
    HAS_FULL_DEPS = True
except ImportError:
    HAS_FULL_DEPS = False

NB_PATH = Path(__file__).resolve().parent.parent / "main.ipynb"


def load_cell_source(cell_id):
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c.get("id") == cell_id:
            return "".join(c["source"])
    raise KeyError(f"Cell {cell_id} not found")


def _install_minimal_stubs():
    """Stub modul eksternal hanya jika belum terpasang agar sel konfigurasi/fungsi murni dapat diuji."""
    for name in ["cv2", "pandas", "seaborn", "yaml", "imagehash", "tqdm", "tqdm.auto",
                 "sklearn", "sklearn.model_selection"]:
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                mod = types.ModuleType(name)
                if name == "pandas":
                    mod.notna = lambda x: x is not None and x == x
                    mod.NaT = None
                elif name == "tqdm.auto":
                    mod.tqdm = lambda it, **kw: it
                elif name == "sklearn.model_selection":
                    mod.GroupShuffleSplit = object
                sys.modules[name] = mod


def exec_snippet(src, ns, stop_before=None):
    if stop_before and stop_before in src:
        src = src[: src.index(stop_before)]
    exec(compile(src, "<notebook>", "exec"), ns)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_minimal_stubs()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.orig_cwd = Path.cwd()
        os.chdir(cls.root)

        cls.ns = {}
        exec_snippet(load_cell_source("5c50e216"), cls.ns)
        exec_snippet(load_cell_source("v13-005"), cls.ns)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.orig_cwd)
        cls.tmp.cleanup()

    def test_class_definitions_and_common_names(self):
        id2name = self.ns["ID_TO_NAME"]
        self.assertFalse(self.ns["UNDEFINED_AS_CLASS"])
        self.assertTrue(self.ns["UNDEFINED_AS_BACKGROUND"])
        self.assertEqual(id2name[0], "Neoregelia punctatissima")
        self.assertEqual(id2name[1], "Neoregelia johannis")
        self.assertEqual(id2name[2], "Vriesea carinata")
        self.assertEqual(id2name[3], "Neoregelia carolinae")
        # The raw folder remains discoverable but is not a model output class.
        self.assertEqual(id2name[4], "Tidak Terdefinisi")
        self.assertEqual(sum(1 for i in id2name if i < 4), 4)
        self.assertEqual(self.ns["COMMON_NAMES"][0], ["Polkadot"])
        self.assertIn("Hijau", self.ns["DISPLAY_NAMES"][1])

    def test_overlap_pct_and_category(self):
        fn = self.ns["overlap_pct_from_boxes"]
        cat = self.ns["overlap_category"]
        # Satu kotak -> 0% (rendah)
        b1 = np.array([[0, 0.5, 0.5, 0.4, 0.4]])
        self.assertEqual(fn(b1), 0.0)
        self.assertEqual(cat(0.0), "rendah")
        # Dua kotak terpisah -> 0% (rendah)
        b2 = np.array([[0, 0.2, 0.2, 0.2, 0.2], [1, 0.8, 0.8, 0.2, 0.2]])
        self.assertEqual(fn(b2), 0.0)
        # Overlap 50% -> sedang
        b50 = np.array([[0, 0.4, 0.5, 0.4, 0.4], [1, 0.6, 0.5, 0.4, 0.4]])
        self.assertAlmostEqual(fn(b50), 50.0, places=1)
        self.assertEqual(cat(fn(b50)), "sedang")
        # Overlap 75% -> tinggi
        b75 = np.array([[0, 0.5, 0.5, 0.4, 0.4], [1, 0.6, 0.5, 0.4, 0.4]])
        self.assertAlmostEqual(fn(b75), 75.0, places=1)
        self.assertEqual(cat(fn(b75)), "tinggi")

    def test_assign_session_id_old_and_new(self):
        from datetime import datetime
        ns = dict(self.ns)
        src = load_cell_source("ac169559")
        exec_snippet(src[: src.index("df_clean['session_id']")], ns)
        assign = ns["assign_session_id"]

        # Parameter lama: SESSION_WINDOW_MINUTES=1, VIDEO_FRAMES_PER_GROUP=15
        ns["SESSION_WINDOW_MINUTES"] = 1
        ns["VIDEO_FRAMES_PER_GROUP"] = 15
        dt = datetime(2026, 11, 9, 14, 13, 45)
        self.assertEqual(
            assign({"filename": "foto.jpg", "class": "Polkadot", "datetime": dt}),
            "Polkadot_20261109_1413",
        )
        self.assertEqual(
            assign({"filename": "vid1_0016.jpg", "class": "Ekor", "datetime": None}),
            "Ekor_vid1_batch_1",
        )

        # Parameter baru: 1 video = 1 kelompok
        ns["VIDEO_FRAMES_PER_GROUP"] = None
        self.assertEqual(
            assign({"filename": "vid1_0000.jpg", "class": "Ekor", "datetime": None}),
            "Ekor_vid1_video",
        )
        self.assertEqual(
            assign({"filename": "vid1_0030.jpg", "class": "Ekor", "datetime": None}),
            "Ekor_vid1_video",
        )
        first_video = assign({"filename": "Bromelia_Hijau (1)_0001.jpg", "class": "Ekor", "datetime": None})
        second_video = assign({"filename": "Bromelia_Hijau (2)_0001.jpg", "class": "Ekor", "datetime": None})
        self.assertNotEqual(first_video, second_video)

    def test_split_groups_balanced_no_leakage(self):
        ns = dict(self.ns)
        s14 = load_cell_source("ac169559")
        start_sp = s14.index("def split_groups_balanced")
        end_sp = s14.index("df_clean['split']")
        exec_snippet(s14[start_sp:end_sp], ns)

        group_sizes = {f"s{g}": 40 for g in range(12)}
        tr, va, te = ns["split_groups_balanced"](group_sizes, (0.7, 0.2, 0.1), seed=42)
        self.assertEqual(len(tr & va), 0)
        self.assertEqual(len(tr & te), 0)
        self.assertEqual(len(va & te), 0)
        self.assertEqual(len(tr | va | te), 12)

    @unittest.skipUnless(HAS_FULL_DEPS, "Membutuhkan cv2, pandas, pyyaml (jalankan di Colab/venv)")
    def test_select_subset_cap(self):
        ns = dict(self.ns)
        s12 = load_cell_source("v13-011")
        exec_snippet(s12[s12.index("def select_subset") :], ns)
        rows = [
            {"class": cls, "session_id": f"{cls}_s{g}", "filename": f"{cls}_{g}_{k}.jpg"}
            for cls in ["Neoregelia punctatissima", "Neoregelia johannis"]
            for g in range(12)
            for k in range(60)
        ]
        sub = ns["select_subset"](pd.DataFrame(rows), cap=500, seed=42)
        for _, d in sub.groupby("class"):
            self.assertLessEqual(len(d), 500)

    @unittest.skipUnless(HAS_FULL_DEPS, "Membutuhkan cv2, pandas, pyyaml (jalankan di Colab/venv)")
    def test_cleaning_blur_dark_duplicate(self):
        ns = dict(self.ns)
        d = self.root / "clean_test"
        d.mkdir(exist_ok=True)
        sharp = np.random.RandomState(0).randint(80, 180, (400, 400, 3), dtype=np.uint8)
        cv2.imwrite(str(d / "sharp1.png"), sharp)
        cv2.imwrite(str(d / "sharp2_dup.png"), sharp)
        cv2.imwrite(str(d / "dark.png"), np.full((400, 400, 3), 10, dtype=np.uint8))
        cv2.imwrite(str(d / "blur.png"), np.full((400, 400, 3), 128, dtype=np.uint8))

        ns["df_raw"] = pd.DataFrame([
            {"filepath": str(d / f), "filename": f, "class": "Neoregelia johannis"}
            for f in ["sharp1.png", "sharp2_dup.png", "dark.png", "blur.png"]
        ])
        exec_snippet(load_cell_source("7e0f029c"), ns)
        exec_snippet(load_cell_source("v13-011"), ns)
        self.assertEqual(set(ns["df_clean"]["filename"]), {"sharp1.png"})

    @unittest.skipUnless(HAS_FULL_DEPS, "Membutuhkan cv2, pandas, pyyaml (jalankan di Colab/venv)")
    def test_roboflow_remap_reversed_order(self):
        ns = dict(self.ns)
        ann = self.root / "annotated_export"
        ds = self.root / "dataset"
        ns["ANNOTATED_DIR"] = ann
        ns["DATASET_DIR"] = ds
        ns["SPLIT_MAP_ROBOFLOW"] = {"train": "train", "valid": "val", "test": "test"}
        for sp in ["train", "valid", "test"]:
            (ann / sp / "labels").mkdir(parents=True, exist_ok=True)
            (ds / "labels" / sp.replace("valid", "val")).mkdir(parents=True, exist_ok=True)

        rf_names = ["Tricolor", "Bromelia Ekor Naga", "Hijau", "Neoregelia punctatissima"]
        (ann / "data.yaml").write_text(yaml.safe_dump({"names": rf_names}), encoding="utf-8")
        (ann / "train" / "labels" / "img1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n3 0.5 0.5 0.2 0.2\n"
        )
        exec_snippet(load_cell_source("v13-021"), ns)
        remapped = [int(line.split()[0]) for line in (ds / "labels" / "train" / "img1.txt").read_text().splitlines()]
        self.assertEqual(remapped, [3, 2, 1, 0])

        (ann / "data.yaml").write_text(yaml.safe_dump({"names": rf_names + ["Tidak Terdefinisi"]}), encoding="utf-8")
        with self.assertRaises(SystemExit):
            exec_snippet(load_cell_source("v13-021"), ns)

    @unittest.skipUnless(HAS_FULL_DEPS, "Membutuhkan cv2, pandas, pyyaml (jalankan di Colab/venv)")
    def test_augmentation_only_in_train(self):
        ns = dict(self.ns)
        ds = self.root / "dataset_aug"
        ns["DATASET_DIR"] = ds
        for sp in ["train", "val", "test"]:
            (ds / "images" / sp).mkdir(parents=True, exist_ok=True)
            (ds / "labels" / sp).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ds / "images" / sp / f"s_{sp}.jpg"), np.full((640, 640, 3), 120, dtype=np.uint8))
            (ds / "labels" / sp / f"s_{sp}.txt").write_text("0 0.5 0.5 0.3 0.3\n")
        cv2.imwrite(str(ds / "images" / "train" / "negative.jpg"), np.full((640, 640, 3), 120, dtype=np.uint8))
        (ds / "labels" / "train" / "negative.txt").write_text("")

        exec_snippet(load_cell_source("bf7a40a2"), ns)
        self.assertTrue(any("_aug_" in p.stem for p in (ds / "images" / "train").glob("*")))
        self.assertFalse(any("_aug_" in p.stem for p in (ds / "images" / "val").glob("*")))
        self.assertFalse(any("_aug_" in p.stem for p in (ds / "images" / "test").glob("*")))
        self.assertFalse(any("negative_aug_" in p.stem for p in (ds / "images" / "train").glob("*")))

    def test_threshold_iou_matching(self):
        ns = dict(self.ns)
        exec_snippet(load_cell_source("v15-thrcode"), ns, stop_before="if 'BEST_SEED_BY_VAL'")
        box = (0.1, 0.1, 0.9, 0.9)
        tp, fp, fn = ns["count_at_threshold"](
            [(0, 0.9, box), (1, 0.8, box)], [(0, box)], 0.5
        )
        self.assertEqual((tp, fp, fn), (1, 1, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
