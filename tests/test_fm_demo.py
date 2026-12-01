"""The course-talk demo (fm_demo.py) on small synthetic inputs; one test reruns it on the locked attempt
where the laptop mirror exists and checks every Table I mean it recomputes against the locked archive."""
import ast
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fm_core as fm  # noqa: E402
import fm_demo as demo  # noqa: E402
import fm_evaluate as ev  # noqa: E402

NODE = shutil.which("node")
# Loads a page's data and Core scripts in Node (no browser) and prints the JSON of one expression over D and Core.
NODE_RUNNER = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const part = id => html.match(new RegExp(`<script id="${id}">([\\s\\S]*?)</script>`))[1];
const { D, Core } = new Function("module", part("data") + "\n" + part("core") + "\nreturn module.exports;")({ exports: {} });
process.stdout.write(JSON.stringify(eval(process.argv[3])));
"""


def page_core(page: str, expression: str):
    """Evaluate an expression over the page's D and Core in Node, as the browser would on load."""
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "page.html").write_text(page, encoding="utf-8")
        (Path(folder) / "run.js").write_text(NODE_RUNNER, encoding="utf-8")
        done = subprocess.run([NODE, "run.js", "page.html", expression], cwd=folder, capture_output=True,
                              text=True, timeout=120, check=True)
    return json.loads(done.stdout)


def synthetic_payload() -> dict:
    """Two classes; two folds of one A and two B queries each, in a different order per fold, with the
    right calls per class of test_pooled_means... (one digit per query: the class called)."""
    calls = {(0, 0, 0): "011", (1, 0, 0): "000", (0, 0, 1): "110", (1, 0, 1): "100",
             (0, 1, 0): "011", (1, 1, 0): "101", (0, 1, 1): "100", (1, 1, 1): "010"}
    return dict(classes=["A", "B"], arms=[dict(key="X", name="X")], size="size", ks=[1, 2], folds=[0, 1], draws=2,
                totals=[2, 4],
                images=[[0, 1, 1, "a0"], [1, 1, 1, "b0"], [1, 1, 1, "b1"], [0, 1, 1, "a1"], [1, 1, 1, "b2"],
                        [1, 1, 1, "b3"]],
                queries=[[0, 1, 2], [4, 3, 5]],  # fold 0: A B B; fold 1: B A B
                episodes=[[[dict(s=[[0], [1]], c={"X": calls[f, ki, d], "size": calls[f, ki, d]}) for d in (0, 1)]
                           for ki in (0, 1)] for f in (0, 1)])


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

    def test_payload_means_rebuild_the_cells_from_the_page_data(self):
        out = demo.payload_means(synthetic_payload())
        for row in ("X", "size"):
            self.assertAlmostEqual(out[row][1], 0.625)
            self.assertAlmostEqual(out[row][2], 0.5)
            self.assertAlmostEqual(out[row]["mean"], 0.5625)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_page_core_rebuilds_the_same_cells_and_flags_a_change(self):
        data = synthetic_payload()
        means = demo.payload_means(data)
        data["locked"] = {row: {str(c): means[row][c] for c in (1, 2, "mean")} for row in means}
        data["shown"] = {row: {c: demo.r3(v) for c, v in cells.items()} for row, cells in data["locked"].items()}
        template = demo.EXPLORER_TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(page_core(demo.explorer_page(template, data), "Core.check()"), {"n": 6, "bad": 0})
        moved = json.loads(json.dumps(data))
        moved["episodes"][1][0][1]["c"]["X"] = "000"  # one changed call in fold 1
        self.assertEqual(page_core(demo.explorer_page(template, moved), "Core.check()")["bad"], 2)  # K=1, K mean
        retyped = json.loads(json.dumps(data))
        retyped["shown"]["size"]["2"] = "0.501"  # a label that is not the rounding of its mean
        self.assertEqual(page_core(demo.explorer_page(template, retyped), "Core.check()")["bad"], 1)
        # the page's size rule: nearest class mean of (width, height), the first class on exact ties
        rule = page_core(demo.explorer_page(template, data),
                         "[[[0,0],[10,0]],[[0,0],[10,0]],[[0,0],[10,0]]].map((m, i) => Core.sizeCall(m, [4,5,6][i], 0))")
        self.assertEqual(rule, [0, 0, 1])
        self.assertEqual(fm.size_predict([np.array([[0, 0]]), np.array([[10, 0]])],
                                         np.array([[4, 0], [5, 0], [6, 0]])).tolist(), rule)

    def test_explorer_page_fills_its_one_slot_and_escapes_the_data(self):
        page = demo.explorer_page(f"<script>const D = {demo.EXPLORER_SLOT};</script>", {"name": "</script>"})
        self.assertEqual(page, '<script>const D = {"name":"<\\/script>"};</script>')
        for broken in ("no slot", demo.EXPLORER_SLOT * 2):
            with self.assertRaises(ValueError):
                demo.explorer_page(broken, {})

    def test_explorer_template_is_offline_and_checks_itself(self):
        template = demo.EXPLORER_TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(template.count(demo.EXPLORER_SLOT), 1)
        self.assertNotRegex(template, r"(?i)((src|href)\s*=\s*[\"']?|url\(\s*[\"']?)(https?:)?//|@import")  # offline
        self.assertIn("CHECK FAILED", template)  # the red line if a recomputed mean differs from Table I
        self.assertIn("unpaired means", template)
        # P11 (1 Dec) ran a post hoc paired check, so the page and its slide pictures must never say there was none
        for source in (template, demo.EXPLORER_TEMPLATE.parent.joinpath("fm_demo.py").read_text(encoding="utf-8")):
            self.assertNotIn("no paired test", source.lower())
        self.assertIn("post hoc paired check (P11)", template)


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
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.demo = demo.open_demo()

    @classmethod
    def tearDownClass(cls):
        cls.demo.folder.cleanup()

    def test_every_table_one_mean_matches_the_locked_archive(self):
        d = self.demo
        recomputed, locked = demo.recompute(d), demo.locked(d)
        self.assertEqual(list(recomputed), [*demo.ARMS, demo.SIZE])
        gaps = demo.differences(recomputed, locked)
        self.assertEqual(len(gaps), 25)
        self.assertTrue(all(gap <= demo.TOLERANCE for *_, gap in gaps), gaps)
        self.assertEqual((demo.r3(recomputed["MIRAGE"][1]), demo.r3(recomputed[demo.SIZE][1])), ("0.495", "0.578"))

    def test_explorer_data_rebuild_table_one_and_the_size_areas(self):
        data = demo.explorer_data(self.demo)  # raises unless both of its own checks pass
        gaps = demo.differences(demo.payload_means(data), demo.locked(self.demo))
        self.assertEqual(len(gaps), 25)
        self.assertTrue(all(gap <= demo.TOLERANCE for *_, gap in gaps), gaps)
        sizes = np.array([image[1:3] for image in data["images"]], dtype=np.float64)
        for f, ids in enumerate(data["queries"]):
            for ki, per_draw in enumerate(data["episodes"][f]):
                for d, ep in enumerate(per_draw):
                    # the embedded sizes, supports and query order give back the stored size calls
                    # (an indexing check; the page's own rule is run in Node below)
                    chosen = fm.size_predict([sizes[g] for g in ep["s"]], sizes[ids])
                    self.assertEqual("".join(map(str, chosen)), ep["c"][demo.SIZE], (f, ki, d))
        first = data["episodes"][0][0][0]["c"]  # fold 0, K = 1, draw 0: the terminal's step 2
        truth = [data["images"][i][0] for i in data["queries"][0]]
        macro = {row: np.mean([np.mean([int(call) == c for call, t in zip(first[row], truth) if t == c])
                               for c in range(len(fm.RARE))]) for row in ("MIRAGE", demo.SIZE)}
        self.assertEqual((demo.r3(macro["MIRAGE"]), demo.r3(macro[demo.SIZE])), ("0.597", "0.450"))
        if NODE:  # the page's own JavaScript on the real data: its check, its size areas, its first episode
            page = demo.explorer_page(demo.EXPLORER_TEMPLATE.read_text(encoding="utf-8"), data)
            found = page_core(page, """({check: Core.check(),
                disagree: D.episodes.flatMap((perK, f) => perK.flatMap((perD, ki) => perD.map((ep, d) => {
                    const m = Core.classMeans(f, ki, d);
                    return D.queries[f].filter((id, j) =>
                        Core.sizeCall(m, D.images[id][1], D.images[id][2]) !== +ep.c[D.size][j]).length;
                }))).reduce((a, b) => a + b, 0),
                first: [Core.r3(Core.macroEpisode(0, 0, 0, "MIRAGE")), Core.r3(Core.macroEpisode(0, 0, 0, D.size))]})""")
            self.assertEqual(found, {"check": {"n": 25, "bad": 0}, "disagree": 0, "first": ["0.597", "0.450"]})


if __name__ == "__main__":
    unittest.main()
