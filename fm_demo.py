"""Live demo for the course talk: Table I's development means, recomputed on a CPU from the cached features.

Not a new result. Every number in step 3 is a mean in Table I of the report (the locked development
results of 14 Nov 2026), and step 3 checks each one against the locked results archive. The demo opens
the study through fm_posthoc.Study, as every post hoc table does: each locked archive is checked against
its pinned SHA256, and the input lock and the feature caches are restored by the locked verifiers into
a temporary folder. It reads no image, needs no GPU or token, and writes nothing outside that folder.

Steps (the cells of fm_demo.ipynb):
  1. verify and load the locked attempt (about 10 s; run it before the talk);
  2. one locked episode, fold 0, K = 1, draw 0 (the first in the locked order, fixed, not chosen for
     its result): MIRAGE's call and the size-only reference's call for every query. An illustration
     of one draw, not a result;
  3. all 100 draws: every development mean in Table I, recomputed and checked;
  4. the width and height of the 146 rare images, all that the size-only reference sees (Fig. 2).

    D:/Few-shot/.venv/Scripts/python.exe -I fm_demo.py run            # in a terminal; Enter before each step
    D:/Few-shot/.venv/Scripts/python.exe -I fm_demo.py notebook       # write fm_demo.ipynb
    D:/Few-shot/.venv/Scripts/python.exe -I fm_demo.py notebook --check
    D:/Few-shot/.venv/Scripts/python.exe -I fm_demo.py package --out <outside the repo>/fm_demo_package.zip

The package holds this file, its notebook, the locked code it imports and the locked archives, with a
README.txt; it runs offline on any computer with Python 3.12.
"""
from __future__ import annotations

import sys
from pathlib import Path

# -I drops the script folder from sys.path; add back this checkout only, as fm_posthoc does.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
import csv  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import numpy as np  # noqa: E402

import fm_core as fm  # noqa: E402
import fm_evaluate as ev  # noqa: E402
import fm_posthoc as ph  # noqa: E402
import fm_prepare as prep  # noqa: E402

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "fm_demo.ipynb"
PLACES = (HERE / "locked" / ph.ATTEMPT,                                    # beside this file (the demo package)
          Path("D:/Few-shot/drive/fm_v1/final") / ph.ATTEMPT,              # the laptop mirror
          Path("/content/drive/MyDrive/octfsl/fm_v1/final") / ph.ATTEMPT)  # Colab, with Drive mounted
# The demo package: this file, its notebook, fm_posthoc.py, the protocol text and every file of the lock's
# code identity (fm_prepare.PROTOCOL and CODE_FILES, both hashed by load_lock), plus the locked archives
# fm_posthoc.Study verifies.
PACKAGE_CODE = ("fm_demo.py", "fm_demo.ipynb", "fm_posthoc.py", prep.PROTOCOL, *prep.CODE_FILES)
PACKAGE_ATTEMPT = ("receipt.json", *ph.PINNED)
PACKAGE_REQUIREMENTS = "numpy==2.5.4\nscipy==1.18.1\npillow==13.0.0\nmatplotlib==3.11.2\n"  # the laptop venv's
ARMS = ("MIRAGE", "DINOv2", "Inception", "RETFound")  # Table I order
SIZE = "size"
NAMES = {"MIRAGE": "MIRAGE (nominee)", "DINOv2": "DINOv2", "Inception": "Inception-v3 (reference)",
         "RETFound": "RETFound", SIZE: "Size-only reference"}
COLUMNS = (*fm.K_DEV, "mean")
TOLERANCE = 1e-9  # the R2 gate: recomputed means equal the locked ones within 1e-9
# Fig. 2's colours and markers (docs/report/fm_v1_paper/make_figures.py), so the plot matches slide and report.
COLORS = dict(zip(fm.RARE, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))
MARKERS = dict(zip(fm.RARE, ("o", "s", "^", "D", "v")))
RIGHT, WRONG = "✓", "✗"  # check mark and ballot x


# =============================================================== pure functions ===
def r3(x: float) -> str:
    """Three decimals, rounded half up from the 12-significant-digit form, as the report's tables are."""
    return str(Decimal(format(float(x), ".12g")).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def class_hits(labels: Sequence[str], calls: Sequence[str], classes: Sequence[str] = fm.RARE) -> np.ndarray:
    """Right calls per class, in class order."""
    hits = np.zeros(len(classes), dtype=np.int64)
    for label, call in zip(labels, calls, strict=True):
        hits[classes.index(label)] += label == call
    return hits


def pooled_means(hits: Mapping[tuple[int, int, int], np.ndarray], totals: np.ndarray,
                 ks: Sequence[int] = fm.K_DEV) -> dict:
    """Table I's development cells from right calls per class, keyed by (fold, K, draw).

    Per draw: add each class's right calls over the folds, divide by the class's query total and
    average the classes (macro recall); then average the draws. "mean" is the K mean of A2 B-1: the
    per-draw mean over K = 1, 2, 4, 8, averaged over the draws.
    """
    pooled: dict[tuple[int, int], np.ndarray] = {}
    folds: dict[tuple[int, int], set[int]] = {}
    for (fold, k, draw), h in hits.items():
        pooled[k, draw] = pooled.get((k, draw), 0) + np.asarray(h)
        folds.setdefault((k, draw), set()).add(fold)
    if len({frozenset(f) for f in folds.values()}) != 1:
        raise ValueError("every (K, draw) must pool the same folds")
    macro = {key: float(np.mean(value / totals)) for key, value in pooled.items()}
    draws = sorted({d for _, d in macro})
    out: dict = {k: float(np.mean([macro[k, d] for d in draws])) for k in ks}
    out["mean"] = float(np.mean([np.mean([macro[k, d] for k in ks]) for d in draws]))
    return out


def differences(recomputed: Mapping[str, Mapping], locked: Mapping[str, Mapping]) -> list[tuple[str, object, float]]:
    """Every (row, column, |recomputed - locked|), in table order."""
    return [(row, column, abs(recomputed[row][column] - locked[row][column]))
            for row in recomputed for column in COLUMNS]


def table_text(recomputed: Mapping[str, Mapping], locked: Mapping[str, Mapping]) -> str:
    """Table I's means as recomputed, then the check against the locked archive."""
    head = "".join(f"{'K=' + str(c):>8}" for c in fm.K_DEV) + f"{'K mean':>9}"
    lines = ["Development macro recall: mean over 100 draws, the five folds pooled (Table I)", "",
             f"{'':26}{head}"]
    for row in recomputed:
        lines.append(f"{NAMES[row]:26}" + "".join(f"{r3(recomputed[row][c]):>8}" for c in fm.K_DEV) +
                     f"{r3(recomputed[row]['mean']):>9}")
    chance = r3(1 / len(fm.RARE))
    lines.append(f"{'Chance':26}" + "".join(f"{chance:>8}" for _ in fm.K_DEV) + f"{chance:>9}")
    found = differences(recomputed, locked)
    wrong = [(row, column, gap) for row, column, gap in found if not gap <= TOLERANCE]
    lines.append("")
    if wrong:
        lines += [f"DIFFERS from the locked results archive: {NAMES[row]}, K {column}: "
                  f"recomputed {recomputed[row][column]!r}, locked {locked[row][column]!r}" for row, column, _ in wrong]
    else:
        lines.append(f"Checked against the locked results archive of 14 Nov 2026: all {len(found)} values match "
                     f"(largest difference {max(gap for *_, gap in found):.1e}).")
    return "\n".join(lines)


def episode_text(episode: ev.Episode, sizes: Mapping[str, tuple[int, int]], arm: str,
                 arm_calls: Sequence[str], size_calls: Sequence[str]) -> str:
    """One episode: its labelled examples with their sizes, right calls per class, then every query."""
    def short(path: str) -> str:
        return path.removeprefix("data/raw/rare/")

    def size(path: str) -> str:
        return "{} x {}".format(*sizes[path])

    n = np.array([episode.labels.count(c) for c in fm.RARE])
    a, s = class_hits(episode.labels, arm_calls), class_hits(episode.labels, size_calls)
    lines = [f"Locked episode {episode.name}: fold {episode.fold} held out, K = {episode.k} labelled "
             f"example{'s' if episode.k > 1 else ''} per disease, draw {episode.draw}", "",
             "Labelled examples (all that either method is shown)"]
    for label, paths in zip(fm.RARE, episode.supports):
        lines += [f"  {label:10} {short(p):20} {size(p):>11}" for p in paths]
    lines += ["", f"{len(episode.queries)} held-out queries: right calls per disease",
              f"  {'disease':10} {'queries':>8} {arm:>8} {'size':>8}"]
    lines += [f"  {c:10} {ni:>8} {ai:>8} {si:>8}" for c, ni, ai, si in zip(fm.RARE, n, a, s)]
    lines += [f"  {'macro recall':19} {r3(np.mean(a / n)):>8} {r3(np.mean(s / n)):>8}"
              "   (this draw and fold only; Table I averages 100 draws)", "",
              f"Query by query ({RIGHT} right, {WRONG} wrong)"]
    order = sorted(range(len(episode.queries)), key=lambda i: fm.RARE.index(episode.labels[i]))
    for i in order:
        label, ac, sc = episode.labels[i], arm_calls[i], size_calls[i]
        lines.append(f"  {label:10} {size(episode.queries[i]):>11}   {arm} {ac:10} {RIGHT if ac == label else WRONG}"
                     f"   size {sc:10} {RIGHT if sc == label else WRONG}")
    return "\n".join(lines)


# ========================================================================= I/O ===
@dataclass
class Demo:
    study: ph.Study
    features: dict[str, ev.Features]
    development: list[ev.Episode]
    folder: tempfile.TemporaryDirectory  # the restored lock and caches; removed when Python exits


def find_attempt(attempt: Path | None = None) -> Path:
    places = (attempt,) if attempt else PLACES
    for place in places:
        if (Path(place) / "receipt.json").exists():
            return Path(place)
    raise FileNotFoundError("locked attempt not found; looked in " + ", ".join(map(str, places)))


def open_demo(attempt: Path | None = None, arms: Sequence[str] = ARMS) -> Demo:
    """Step 1: verify the locked attempt and load the episodes and each arm's features."""
    start = time.perf_counter()
    attempt = find_attempt(attempt)
    folder = tempfile.TemporaryDirectory(prefix="fm_demo_", ignore_cleanup_errors=True)
    study = ph.Study(attempt, Path(folder.name))
    print(f"Locked attempt {attempt.name}: {len(ph.PINNED)} archives match their pinned SHA256.")
    print("Input lock restored; its protocol and code identity equal this checkout's.")
    print(f"Sealed nominee: {ph.NOMINEE}.")
    features = {}
    for arm in arms:
        features[arm] = study.features(arm)
        images, width = features[arm].values.shape
        print(f"  {NAMES[arm]:26} {images:,} images x {width:,} features, matched to the input lock")
    rare = len(study.sizes)
    print(f"  ({rare} rare + {images - rare:,} Kermany images each; the {len(study.queries)} external images "
          "are not needed here)")
    development = study.episodes("development")
    print(f"{len(development):,} locked development episodes: 5 folds x 4 values of K x 100 draws. "
          f"[{time.perf_counter() - start:.1f} s]")
    return Demo(study, features, development, folder)


def episode(demo: Demo, fold: int = 0, k: int = 1, draw: int = 0) -> ev.Episode:
    return next(e for e in demo.development if (e.fold, e.k, e.draw) == (fold, k, draw))


def arm_calls(demo: Demo, e: ev.Episode, arm: str) -> list[str]:
    """The locked classifier (section 6): cosine to each class's mean unit feature; the nearest class."""
    scores, _ = ev.predict_episode(demo.features[arm], e, "prototype")
    return [fm.RARE[i] for i in np.argmax(scores, axis=1)]


def size_calls(demo: Demo, e: ev.Episode) -> list[str]:
    """The size-only reference (A2 N-1): the class whose mean labelled (width, height) is nearest."""
    sizes = demo.study.sizes
    chosen = fm.size_predict([np.array([sizes[p] for p in paths]) for paths in e.supports],
                             np.array([sizes[q] for q in e.queries]))
    return [fm.RARE[i] for i in chosen]


def show_episode(demo: Demo, fold: int = 0, k: int = 1, draw: int = 0, arm: str = ph.NOMINEE) -> None:
    """Step 2."""
    e = episode(demo, fold, k, draw)
    print(episode_text(e, demo.study.sizes, arm, arm_calls(demo, e, arm), size_calls(demo, e)))


def query_totals(development: Sequence[ev.Episode]) -> np.ndarray:
    """Queries per class over the five folds (every episode of a fold has the same queries)."""
    first = {}
    for e in development:
        first.setdefault(e.fold, e)
    return sum(np.array([e.labels.count(c) for c in fm.RARE]) for e in first.values())


def recompute(demo: Demo) -> dict[str, dict]:
    totals = query_totals(demo.development)
    out = {arm: pooled_means({(e.fold, e.k, e.draw): class_hits(e.labels, arm_calls(demo, e, arm))
                              for e in demo.development}, totals) for arm in demo.features}
    out[SIZE] = pooled_means({(e.fold, e.k, e.draw): ev.size_hits(e, demo.study.sizes)
                              for e in demo.development}, totals)
    return out


def locked(demo: Demo) -> dict[str, dict]:
    """Table I's sources in the locked results archive: nomination.json and size_only_reference.csv."""
    nomination = json.loads(demo.study.results.text("reports/nomination/nomination.json"))
    out = {arm: {**{k: nomination["arms"][arm]["k_scores"][str(k)] for k in fm.K_DEV},
                 "mean": nomination["arms"][arm]["score"]} for arm in demo.features}
    rows = {r["k"]: float(r["mean"]) for r in csv.DictReader(io.StringIO(
        demo.study.results.text("reports/legacy/size_only_reference.csv"))) if r["phase"] == "development"}
    out[SIZE] = {**{k: rows[str(k)] for k in fm.K_DEV}, "mean": rows[ev.K_MEAN_LABEL]}
    return out


def show_table(demo: Demo) -> None:
    """Step 3."""
    start = time.perf_counter()
    recomputed = recompute(demo)
    print(table_text(recomputed, locked(demo)))
    print(f"[{len(demo.development) * (len(demo.features) + 1):,} episodes scored in "
          f"{time.perf_counter() - start:.1f} s]")


def plot_sizes(demo: Demo) -> None:
    """Step 4: Fig. 2, drawn live from the locked image inventory."""
    import matplotlib.pyplot as plt

    inventory = [r for r in prep.read_csv(demo.study.lock / "image_inventory.csv") if r["label"] in fm.RARE]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for label in fm.RARE:
        for split, filled in (("train", True), ("test", False)):
            points = np.array([(int(r["width"]), int(r["height"])) for r in inventory
                               if r["label"] == label and r["split"] == split])
            ax.scatter(points[:, 0], points[:, 1], s=60 if filled else 110, marker=MARKERS[label],
                       c=COLORS[label] if filled else "none", edgecolors="white" if filled else COLORS[label],
                       linewidths=0.6 if filled else 1.6, label=label if filled else None, zorder=3)
    ax.set_xlabel("Image width (pixels)", fontsize=13)
    ax.set_ylabel("Image height (pixels)", fontsize=13)
    ax.set_title(f"All the size-only reference sees: two numbers for each of the {len(inventory)} rare images",
                 fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(color="#e6e5e0", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=11, loc="upper left", title="filled: development\nopen: hold-out",
              title_fontsize=10)
    plt.show()


# ==================================================================== notebook ===
INTRO = r"""# Live demo: Table I from the cached features, on a CPU

Every number in step 3 is a mean in **Table I** of the report, recomputed here from the features
cached on 13 Nov 2026 and the locked episodes, and checked against the locked results archive. It is
not a new result. Step 2 shows one locked episode as an illustration; one draw is not a result.

It reads no image and needs no GPU or token. Every archive is checked against its pinned SHA256, and
the locked verifiers restore the input lock and the features into a temporary folder; nothing else is
written. The code is `fm_demo.py`; this notebook is built from it (`fm_demo.py notebook`).

**On the laptop:** open this file in VS Code from the repository folder, pick the kernel of
`D:/Few-shot/.venv` (it needs `ipykernel`), and run cell 1 before the talk. Zoom in (Ctrl +) so the
output is large enough to read from the back.
**On Colab:** a CPU runtime is enough. Cell 1 mounts Drive (it needs the shortcut to the `octfsl`
folder) and clones the public repository.
**Without Jupyter:** `D:/Few-shot/.venv/Scripts/python.exe -I fm_demo.py run` prints the same steps
in a terminal, one per Enter.
"""
CELLS = (
    '''# 1. Verify and load (about 10 s on the laptop: run it before the talk)
import os, subprocess, sys
if "google.colab" in sys.modules:  # Colab only: mount Drive and clone the public repository
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists("/content/repo"):
        subprocess.run(["git", "clone", "-q", "https://github.com/Malnoad/Few-shot-rare-diseases",
                        "/content/repo"], check=True)
    os.chdir("/content/repo")
sys.path.insert(0, os.getcwd())
import fm_demo

demo = fm_demo.open_demo()''',
    '''# 2. One locked episode: fold 0, K = 1, draw 0, the first in the locked order (fixed, not chosen)
fm_demo.show_episode(demo, fold=0, k=1, draw=0)''',
    '''# 3. All 100 draws: every development mean in Table I, recomputed and checked against the locked archive
fm_demo.show_table(demo)''',
    '''# 4. All the size-only reference sees: width and height of the 146 rare images (Fig. 2)
fm_demo.plot_sizes(demo)''',
)


def build() -> str:
    import fm_notebook as nb

    return nb.notebook(NOTEBOOK.name, INTRO, CELLS, "", gpu=False)


# ===================================================================== package ===
PACKAGE_README = f"""Live demo: Table I of the report, recomputed on a CPU from the cached features
==============================================================================

This folder runs on any computer with Python 3.12, offline, in about 15 seconds. It holds the
demo code (fm_demo.py, fm_demo.ipynb), the locked study code it imports, and the locked archives
of {ph.ATTEMPT} in locked/: the input lock, the features of the four frozen encoders and the
locked results. It holds no image and no model.

The demo checks every archive against its pinned SHA256 and the code against the input lock,
restores them into a temporary folder, and recomputes the 25 development means of Table I (four
encoders and the size-only reference, K = 1, 2, 4, 8 and the K mean). Each one is compared with
the locked results archive. It is not a new result. Nothing is written outside the temporary folder.

Setup (once)
  python -m venv .venv
  .venv\\Scripts\\activate            (Linux/macOS: source .venv/bin/activate)
  pip install -r requirements-demo.txt

Run in a terminal (Enter before each step; add --plot for the image-size chart)
  python -I fm_demo.py run

Run as a notebook
  pip install ipykernel              (or: pip install notebook, then: jupyter notebook)
  Open fm_demo.ipynb in VS Code, pick the .venv kernel, and run the cells in order.

Steps
  1. Verify and load (run it before the talk).
  2. One locked episode (fold 0, K = 1, draw 0, the first in the locked order): MIRAGE's call
     and the size-only reference's call for every query. One draw; an illustration, not a result.
  3. All 100 draws: Table I's development means, recomputed and checked.
  4. Width and height of the 146 rare images: all that the size-only reference sees (Fig. 2).

Source: https://github.com/Malnoad/Few-shot-rare-diseases (fm_demo.py; rebuild this package with
python -I fm_demo.py package --out <zip>).
"""


def package(out: Path, attempt: Path | None = None) -> None:
    """Write the demo package: code beside locked/<attempt>/, each archive checked against its pin first."""
    if out.resolve().is_relative_to(HERE) or out.suffix != ".zip":
        raise ValueError("write the package as a .zip outside the repository")
    attempt = find_attempt(attempt)
    receipt = prep.read_json(attempt / "receipt.json")
    for name, digest in ph.PINNED.items():
        if prep.sha256(attempt / name) != digest or ("/" not in name and receipt["files"][name]["sha256"] != digest):
            raise ValueError(f"{name} differs from its pinned SHA256")
    top = out.stem
    with zipfile.ZipFile(out, "w") as z:
        for name in PACKAGE_CODE:
            z.write(HERE / name, f"{top}/{name}", compress_type=zipfile.ZIP_DEFLATED)
        for name in PACKAGE_ATTEMPT:  # the archives are already compressed: stored as they are
            z.write(attempt / name, f"{top}/locked/{ph.ATTEMPT}/{name}", compress_type=zipfile.ZIP_STORED)
        z.writestr(f"{top}/README.txt", PACKAGE_README, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(f"{top}/requirements-demo.txt", PACKAGE_REQUIREMENTS, compress_type=zipfile.ZIP_DEFLATED)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB): {len(PACKAGE_CODE)} code files, "
          f"{len(PACKAGE_ATTEMPT)} locked files, README.txt, requirements-demo.txt")


# ======================================================================== main ===
def run(attempt: Path | None, pause: bool, plot: bool) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    def step(title: str) -> None:
        if pause:
            input(f"\n[Enter] {title} ")
        else:
            print(f"\n== {title}")

    step("1. Verify and load")
    demo = open_demo(attempt)
    step("2. One locked episode: fold 0, K = 1, draw 0, the first in the locked order")
    show_episode(demo)
    step("3. All 100 draws: Table I, recomputed and checked")
    show_table(demo)
    if plot:
        step("4. All the size-only reference sees (Fig. 2)")
        plot_sizes(demo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run", help="the demo in a terminal")
    live.add_argument("--attempt", type=Path, help="locked attempt folder (default: the laptop mirror or Colab Drive)")
    live.add_argument("--no-pause", action="store_true", help="do not wait for Enter between steps")
    live.add_argument("--plot", action="store_true", help="also draw step 4 in a window")
    book = commands.add_parser("notebook", help="write fm_demo.ipynb from this file")
    book.add_argument("--check", action="store_true", help="only check that the committed notebook is this output")
    pack = commands.add_parser("package", help="zip the demo with its code and the locked archives")
    pack.add_argument("--out", type=Path, required=True, help="the .zip to write, outside the repository")
    pack.add_argument("--attempt", type=Path, help="locked attempt folder (default: as for run)")
    args = parser.parse_args()
    if args.command == "run":
        run(args.attempt, not args.no_pause, args.plot)
    elif args.command == "package":
        package(args.out, args.attempt)
    elif args.check:
        if not NOTEBOOK.exists() or NOTEBOOK.read_text(encoding="utf-8").replace("\r\n", "\n") != build():
            raise SystemExit(f"{NOTEBOOK.name} differs from fm_demo.py: rebuild it")
        print(f"{NOTEBOOK.name} matches fm_demo.py")
    else:
        NOTEBOOK.write_text(build(), encoding="utf-8", newline="\n")
        print("wrote", NOTEBOOK.name)


if __name__ == "__main__":
    main()
