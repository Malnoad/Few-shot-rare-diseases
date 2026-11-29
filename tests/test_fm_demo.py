"""The course-talk demo (fm_demo.py) on small synthetic inputs; one test reruns it on the locked attempt
where the laptop mirror exists and checks every Table I mean it recomputes against the locked archive."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fm_core as fm  # noqa: E402
import fm_demo as demo  # noqa: E402
import fm_evaluate as ev  # noqa: E402


class Pure(unittest.TestCase):
    def test_rounding_is_half_up_from_the_short_form(self):
        self.assertEqual(demo.r3(0.7264999999999999), "0.727")  # the report's rule; plain round() gives 0.726
        self.assertEqual(demo.r3(0.4947759124306493), "0.495")
        self.assertEqual(demo.r3(0.2), "0.200")

    def test_class_hits(self):
        hits = demo.class_hits(["CSC", "CSC", "RP", "MH"], ["CSC", "MH", "RP", "CSC"])
        self.assertEqual(hits.tolist(), [1, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            demo.class_hits(["CSC"], ["CSC", "MH"])  # calls must align with labels

    def test_pooled_means_pool_folds_then_average_classes_then_draws(self):
        totals = np.array([2, 4])  # two classes; each fold holds half of every class
        hits = {(0, 1, 0): [1, 2], (1, 1, 0): [1, 0],   # K=1 draw 0: pooled [2, 2] -> (1 + 0.5) / 2 = 0.75
                (0, 1, 1): [0, 1], (1, 1, 1): [1, 1],   # K=1 draw 1: pooled [1, 2] -> (0.5 + 0.5) / 2 = 0.5
                (0, 2, 0): [1, 2], (1, 2, 0): [1, 2],   # K=2 draw 0: pooled [2, 4] -> 1.0
                (0, 2, 1): [0, 0], (1, 2, 1): [0, 0]}   # K=2 draw 1: 0.0
        out = demo.pooled_means({key: np.array(v) for key, v in hits.items()}, totals, ks=(1, 2))
        self.assertAlmostEqual(out[1], 0.625)
        self.assertAlmostEqual(out[2], 0.5)
        self.assertAlmostEqual(out["mean"], 0.5625)  # draw 0: (0.75 + 1) / 2; draw 1: (0.5 + 0) / 2
        del hits[1, 2, 1]
        with self.assertRaises(ValueError):  # a (K, draw) missing a fold is refused, not averaged
            demo.pooled_means({key: np.array(v) for key, v in hits.items()}, totals, ks=(1, 2))

    def test_table_reports_a_mismatch(self):
        row = {**{k: 0.5 for k in fm.K_DEV}, "mean": 0.5}
        same = demo.table_text({"MIRAGE": row, demo.SIZE: row}, {"MIRAGE": row, demo.SIZE: row})
        self.assertIn("all 10 values match", same)
        self.assertNotIn("DIFFERS", same)
        moved = demo.table_text({"MIRAGE": row, demo.SIZE: row}, {"MIRAGE": {**row, 2: 0.5 + 1e-6}, demo.SIZE: row})
        self.assertIn("DIFFERS from the locked results archive: MIRAGE (nominee), K 2", moved)
        self.assertNotIn("values match", moved)

    def test_episode_text_counts_right_calls(self):
        supports = tuple((f"data/raw/rare/{c}/01.PNG",) for c in fm.RARE)
        queries = tuple(f"data/raw/rare/{c}/02.PNG" for c in fm.RARE)
        e = ev.Episode(0, 1, 0, supports, queries, fm.RARE)
        sizes = {p: (100 + i, 200 + i) for i, p in enumerate(sorted({*queries, *(s[0] for s in supports)}))}
        text = demo.episode_text(e, sizes, "MIRAGE", list(fm.RARE), ["CSC"] * 5)
        self.assertRegex(text, r"macro recall +1\.000 +0\.200 ")
        self.assertEqual(text.count(demo.RIGHT), 5 + 1 + 1)  # MIRAGE 5, size 1, plus the legend
        self.assertIn("CSC/01.PNG", text)


class Notebook(unittest.TestCase):
    def test_committed_notebook_is_the_builder_output(self):
        self.assertEqual(demo.NOTEBOOK.read_text(encoding="utf-8").replace("\r\n", "\n"), demo.build())

    def test_cells_parse(self):
        cells = json.loads(demo.build())["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        self.assertEqual(len(code), 4)
        for text in code:
            ast.parse(text)


class Package(unittest.TestCase):
    def test_package_carries_the_whole_code_identity(self):
        self.assertTrue(set(demo.prep.CODE_FILES) <= set(demo.PACKAGE_CODE))  # load_lock hashes every one,
        self.assertIn(demo.prep.PROTOCOL, demo.PACKAGE_CODE)                  # and the protocol text
        self.assertTrue(set(demo.ph.PINNED) <= set(demo.PACKAGE_ATTEMPT))     # Study checks every one
        self.assertIn("receipt.json", demo.PACKAGE_ATTEMPT)
        for name in demo.PACKAGE_CODE:
            self.assertTrue((demo.HERE / name).is_file(), name)
        self.assertEqual(demo.PLACES[0], demo.HERE / "locked" / demo.ph.ATTEMPT)  # a package finds its own copy first

    def test_package_refuses_a_path_inside_the_repository(self):
        with self.assertRaises(ValueError):
            demo.package(demo.HERE / "fm_demo_package.zip")
        with self.assertRaises(ValueError):
            demo.package(Path(tempfile.gettempdir()) / "fm_demo_package.tar")


@unittest.skipUnless(any((p / "receipt.json").exists() for p in demo.PLACES), "no copy of the locked attempt here")
class LockedAttempt(unittest.TestCase):
    def test_every_table_one_mean_matches_the_locked_archive(self):
        with contextlib.redirect_stdout(io.StringIO()):
            d = demo.open_demo()
            recomputed, locked = demo.recompute(d), demo.locked(d)
        d.folder.cleanup()
        self.assertEqual(list(recomputed), [*demo.ARMS, demo.SIZE])
        gaps = demo.differences(recomputed, locked)
        self.assertEqual(len(gaps), 25)
        self.assertTrue(all(gap <= demo.TOLERANCE for *_, gap in gaps), gaps)
        self.assertEqual((demo.r3(recomputed["MIRAGE"][1]), demo.r3(recomputed[demo.SIZE][1])), ("0.495", "0.578"))


if __name__ == "__main__":
    unittest.main()
