"""Post hoc analyses P11 and P12 (rules in protocols.md, committed 1 Dec 2026 before any of their numbers).

P11: paired size-only against each model, per draw, on the locked development episodes.
P12: cue probe (ridge from frozen features to image size and border) and removal (project the cue
directions out of the features, rerun the locked prototype evaluation), against a variance-matched
random control.

Both are post hoc, written after the Phase-1 results ("rule fixed after first look"). They never replace
a locked or E result. The study is opened through fm_posthoc.Study (every archive checked against its
pinned SHA256); nothing here edits a hashed or frozen file. Outputs go to results/fm_v1/posthoc_dec/.

    D:/Few-shot/.venv/Scripts/python.exe -I fm_posthoc_dec.py p11
    D:/Few-shot/.venv/Scripts/python.exe -I fm_posthoc_dec.py p12
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import fm_core as fm  # noqa: E402
import fm_demo as demo  # noqa: E402
import fm_evaluate as ev  # noqa: E402
import fm_posthoc as ph  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "fm_v1" / "posthoc_dec"
COLUMNS = demo.COLUMNS  # K = 1, 2, 4, 8 and "mean"
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
SHUFFLES = 20
CONTROL_REPEATS = 20
MAX_ROUNDS = 5
CUES = ("log_width", "log_height", "aspect_ratio", "border_share")
KERMANY_CUES = CUES[:3]  # Kermany's border share is near 0: no border probe
NS_KERMANY_FOLDS, NS_SHUFFLE, NS_CONTROL = 15101, 15102, 15103
P11_DISCLOSURE = ("Post hoc (P11), rule fixed after first look: written 1 Dec 2026 after the Phase-1 results, the "
                  "examiner's informal paired check of 29 Nov and the demo page of 30 Nov, which showed both arms' "
                  "per-draw values. A spread over support draws, not a confidence interval.")
P12_LIMITS = ("Post hoc (P12), written 1 Dec 2026 after all Phase-1 results and E1. Linear decodability is not use. "
              "Size and border differ by disease here, so removing them can also remove disease information. A drop "
              "beyond the random band is evidence that cue-correlated directions carried part of the score, not a "
              "measured share.")


# =============================================================== pure functions ===
def per_draw_macro(hits: Mapping[tuple[int, int, int], np.ndarray], totals: np.ndarray,
                   ks: Sequence[int] = fm.K_DEV) -> dict[object, np.ndarray]:
    """Table I's unit per draw: right calls per class added over the folds, divided by the class totals, averaged
    over the classes. Returns {K: values over draws in draw order, "mean": the per-draw mean over K}."""
    pooled: dict[tuple[int, int], np.ndarray] = {}
    folds: dict[tuple[int, int], set[int]] = {}
    for (fold, k, draw), h in hits.items():
        pooled[k, draw] = pooled.get((k, draw), 0) + np.asarray(h)
        folds.setdefault((k, draw), set()).add(fold)
    if len({frozenset(f) for f in folds.values()}) != 1:
        raise ValueError("every (K, draw) must pool the same folds")
    draws = sorted({d for _, d in pooled})
    out: dict[object, np.ndarray] = {k: np.array([float(np.mean(pooled[k, d] / totals)) for d in draws]) for k in ks}
    out["mean"] = np.mean([out[k] for k in ks], axis=0)
    return out


def paired_summary(differences: np.ndarray) -> dict:
    """Mean, SD, 5th and 95th percentile (fm_evaluate.draw_summary) and the counts above, at and below 0."""
    mean, sd, p05, p95 = ev.draw_summary(list(map(float, differences)))
    d = np.asarray(differences)
    return dict(n=len(d), mean=mean, sd=sd, p05=p05, p95=p95, above=int((d > 0).sum()), at=int((d == 0).sum()),
                below=int((d < 0).sum()))


def p11_word(summary: Mapping, model: str = "MIRAGE") -> str:
    """The words fixed in rule P11."""
    if summary["p05"] > 0:
        return "size-only ahead"
    if summary["p95"] < 0:
        return f"{model} ahead"
    return "not separated"


def band_word(change: float, control_changes: Sequence[float]) -> str:
    """The words fixed in rule P12, read against the matched control's 5th-95th percentile."""
    low, high = np.percentile(np.asarray(control_changes, dtype=np.float64), [5, 95])
    if change < low:
        return "drop beyond the random band"
    if change > high:
        return "rise beyond the random band"
    return "within the random band"


def r2(y: np.ndarray, predicted: np.ndarray) -> float:
    """1 - SSE / SST around the mean of y."""
    y = np.asarray(y, dtype=np.float64)
    total = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - predicted) ** 2).sum()) / total if total > 0 else float("nan")


class Ridge:
    """Ridge on features centred and scaled with the fitting rows only; solved through one SVD, so every penalty
    and every target (true or shuffled) shares it."""

    def __init__(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        sd = x.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.u, self.s, self.vt = np.linalg.svd((x - self.mean) / self.sd, full_matrices=False)

    def coef(self, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        """Coefficients in the raw feature space and the intercept: prediction = x @ w + b."""
        y = np.asarray(y, dtype=np.float64)
        w_scaled = self.vt.T @ ((self.s / (self.s ** 2 + alpha)) * (self.u.T @ (y - y.mean())))
        w = w_scaled / self.sd
        return w, float(y.mean() - self.mean @ w)


def inner_splits(n: int, parts: int = 5) -> list[np.ndarray]:
    """Deterministic inner split of a fitting set: row i goes to part i mod 5 (rows in a fixed path order)."""
    return [np.arange(n) % parts == p for p in range(parts)]


class InnerCV:
    """A 5-fold inner split of one fitting set, with each part's ridge decomposed once, so that every cue, every
    shuffle and every penalty reuses it (the numbers are the same as refitting each time)."""

    def __init__(self, x: np.ndarray):
        self.x = np.asarray(x, dtype=np.float64)
        self.parts = [(held, Ridge(self.x[~held])) for held in inner_splits(len(self.x))]

    def r2s(self, y: np.ndarray, alphas: Sequence[float] = ALPHAS) -> np.ndarray:
        """Pooled held-out R² of each penalty."""
        predicted = np.zeros((len(alphas), len(y)))
        for held, model in self.parts:
            for a, alpha in enumerate(alphas):
                w, b = model.coef(y[~held], alpha)
                predicted[a, held] = self.x[held] @ w + b
        return np.array([r2(y, p) for p in predicted])

    def best_alpha(self, y: np.ndarray, alphas: Sequence[float] = ALPHAS) -> float:
        """The penalty with the best inner held-out R² (the first in listed order on a tie)."""
        return float(alphas[int(np.argmax(self.r2s(y, alphas)))])


def inner_r2(x: np.ndarray, y: np.ndarray, alphas: Sequence[float] = ALPHAS) -> np.ndarray:
    """Pooled held-out R² of each penalty over a 5-fold inner split of (x, y)."""
    return InnerCV(x).r2s(y, alphas)


def choose_alpha(x: np.ndarray, y: np.ndarray, alphas: Sequence[float] = ALPHAS) -> float:
    """The penalty with the best inner held-out R² (the first in listed order on a tie)."""
    return InnerCV(x).best_alpha(y, alphas)


def orthonormal(columns: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """An orthonormal basis (p x m) of the given column vectors; directions with no new length are dropped."""
    q, r = np.linalg.qr(np.asarray(columns, dtype=np.float64))
    keep = np.abs(np.diag(r)) > tol * max(1.0, float(np.abs(np.diag(r)).max(initial=0.0)))
    return q[:, keep]


def extend_basis(basis: np.ndarray, new: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Add new directions to an orthonormal basis, keeping only their part orthogonal to it. A direction with
    (almost) nothing new is dropped before the QR step, and a second pass removes rounding left in the basis."""
    new = np.asarray(new, dtype=np.float64)
    length = np.linalg.norm(new, axis=0)
    for _ in range(2):
        if basis.shape[1]:
            new = new - basis @ (basis.T @ new)
    new = new[:, np.linalg.norm(new, axis=0) > tol * np.maximum(length, 1e-300)]
    if not new.shape[1]:
        return basis
    added = orthonormal(new)
    if basis.shape[1]:
        added = orthonormal(added - basis @ (basis.T @ added))
    return np.hstack([basis, added]) if basis.shape[1] else added


def project_out(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """x - x D Dᵀ: the rows with the basis directions removed (Ravfogel et al. 2020, linear)."""
    return x - (x @ basis) @ basis.T if basis.shape[1] else x.copy()


def span_control(centred: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """m random orthonormal directions from the span of the centred fitting rows (random Gaussian combinations
    of the rows), so the control removes variance of the same kind as the cue directions."""
    if m == 0:
        return np.zeros((centred.shape[1], 0))
    return orthonormal((rng.standard_normal((m, centred.shape[0])) @ centred).T)


def variance_share(centred: np.ndarray, basis: np.ndarray) -> float:
    """Share of the centred rows' total variance that lies in the basis directions."""
    total = float((centred ** 2).sum())
    return float(((centred @ basis) ** 2).sum()) / total if basis.shape[1] and total > 0 else 0.0


# ========================================================================= I/O ===
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gate(d: demo.Demo) -> float:
    """Every arm's per-K means and K mean equal the locked archive within 1e-9 (the R2 gate), or stop."""
    gaps = demo.differences(demo.recompute(d), demo.locked(d))
    worst = max(gap for *_, gap in gaps)
    if not worst <= demo.TOLERANCE:
        raise SystemExit(f"gate failed: a recomputed mean differs from the locked archive by {worst!r}")
    return worst


def hits_for(d: demo.Demo, arm: str, features: ev.Features | None = None,
             episodes: Sequence[ev.Episode] | None = None) -> dict[tuple[int, int, int], np.ndarray]:
    """Right calls per class for each episode, with the locked prototype classifier on the given features."""
    features = features or d.features[arm]
    out = {}
    for e in episodes if episodes is not None else d.development:
        scores, _ = ev.predict_episode(features, e, "prototype")
        out[e.fold, e.k, e.draw] = demo.class_hits(e.labels, [fm.RARE[i] for i in np.argmax(scores, axis=1)])
    return out


def run_p11(d: demo.Demo) -> dict:
    worst = gate(d)
    totals = demo.query_totals(d.development)
    size = per_draw_macro({(e.fold, e.k, e.draw): ev.size_hits(e, d.study.sizes) for e in d.development}, totals)
    rows, summary = [], {}
    for arm in demo.ARMS:
        model = per_draw_macro(hits_for(d, arm), totals)
        for column in COLUMNS:
            s = paired_summary(size[column] - model[column])
            primary = arm == "MIRAGE" and column in (1, "mean")
            word = p11_word(s, demo.NAMES[arm].split(" ")[0]) if primary else ""
            rows.append(dict(comparison=f"size-only minus {arm}", K=column, primary=primary, word=word, **s,
                             size_mean=float(size[column].mean()), model_mean=float(model[column].mean())))
            summary[f"{arm}|{column}"] = rows[-1]
    write_csv(OUT / "P11_paired_size_minus_model.csv", rows)
    meta = dict(rule="P11 (protocols.md, commit d2d6ba4)", gate_largest_difference=worst, disclosure=P11_DISCLOSURE,
                attempt=ph.ATTEMPT, rows=len(rows))
    (OUT / "P11_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return dict(meta=meta, rows=rows)


def cue_table(geometry: Mapping[str, Mapping[str, float]], paths: Sequence[str], cues: Sequence[str]) -> np.ndarray:
    values = {"log_width": lambda g: np.log(g["width"]), "log_height": lambda g: np.log(g["height"]),
              "aspect_ratio": lambda g: g["aspect_ratio"], "border_share": lambda g: g["border_share"]}
    return np.array([[values[c](geometry[p]) for c in cues] for p in paths], dtype=np.float64)


def outer_probe(x: np.ndarray, y: np.ndarray, folds: np.ndarray, rng: np.random.Generator,
                labels: np.ndarray | None = None) -> dict:
    """Cross-validated R² of a ridge probe (penalty chosen inside each training part), its shuffled baseline
    (the cue permuted within each training part, 20 repeats) and, given labels, the class-mean predictor."""
    predicted = np.zeros(len(y))
    shuffled = np.zeros((SHUFFLES, len(y)))
    by_class = np.zeros(len(y))
    for f in np.unique(folds):
        test, train = folds == f, folds != f
        model, inner = Ridge(x[train]), InnerCV(x[train])
        w, b = model.coef(y[train], inner.best_alpha(y[train]))
        predicted[test] = x[test] @ w + b
        for s in range(SHUFFLES):
            perm = rng.permutation(y[train])
            w, b = model.coef(perm, inner.best_alpha(perm))
            shuffled[s, test] = x[test] @ w + b
        if labels is not None:
            means = {c: y[train][labels[train] == c].mean() for c in np.unique(labels[train])}
            by_class[test] = [means.get(c, y[train].mean()) for c in labels[test]]
    base = np.array([r2(y, p) for p in shuffled])
    out = dict(r2=r2(y, predicted), shuffled_mean=float(base.mean()), shuffled_p95=float(np.percentile(base, 95)))
    if labels is not None:
        out["class_mean_r2"] = r2(y, by_class)
    return out


def decodable(inner: InnerCV, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Held-out R² inside a fitting set (best over the penalty grid) and the 95th percentile of the same quantity
    with the cue shuffled (20 repeats): the stopping check of rule P12."""
    real = float(inner.r2s(y).max())
    base = [float(inner.r2s(rng.permutation(y)).max()) for _ in range(SHUFFLES)]
    return real, float(np.percentile(base, 95))


def run_p12(d: demo.Demo, log: Callable[[str], None] = print) -> dict:
    gate(d)
    geometry = ph.locked_geometry(d.study)
    totals = demo.query_totals(d.development)
    dev_paths = sorted({p for e in d.development for p in e.queries})
    fold_of = {p: e.fold for e in d.development for p in e.queries}
    label_of = {p: l for e in d.development for p, l in zip(e.queries, e.labels)}
    missing = [p for p in dev_paths if p not in geometry]
    if missing:
        raise SystemExit(f"{len(missing)} development images have no locked geometry row")
    folds = np.array([fold_of[p] for p in dev_paths])
    labels = np.array([label_of[p] for p in dev_paths])
    cues_dev = cue_table(geometry, dev_paths, CUES)
    episodes_by_fold = {f: [e for e in d.development if e.fold == f] for f in sorted(set(folds))}

    # Kermany probe set: cached Kermany images, 5 folds grouped by patient ID (stream 15101)
    pid = {}
    with (HERE / "data" / "manifest.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid[r["path"].replace("\\", "/")] = r["pid"]
    any_features = d.features[demo.ARMS[0]]
    kermany_paths = sorted(p for p in any_features.index if "OCT2017" in p and p in geometry)
    ids = sorted({pid[p.replace("\\", "/")] for p in kermany_paths})
    order = fm.stream(42, NS_KERMANY_FOLDS).permutation(len(ids))
    fold_of_id = {ids[i]: rank % 5 for rank, i in enumerate(order)}
    kermany_folds = np.array([fold_of_id[pid[p.replace("\\", "/")]] for p in kermany_paths])
    cues_kermany = cue_table(geometry, kermany_paths, KERMANY_CUES)

    probe_rows, round_rows, result_rows = [], [], []
    for m_index, arm in enumerate(demo.ARMS):
        start = time.perf_counter()
        feats = d.features[arm]
        x_all = np.asarray(feats.values, dtype=np.float64)
        x_dev = feats.select(dev_paths).astype(np.float64)
        x_ker = feats.select(kermany_paths).astype(np.float64)
        # ---- step 1, probe
        for c, cue in enumerate(CUES):
            res = outer_probe(x_dev, cues_dev[:, c], folds, fm.stream(42, NS_SHUFFLE, m_index, c, 0), labels)
            probe_rows.append(dict(model=arm, set="development 124 (locked folds)", cue=cue, **res))
        for c, cue in enumerate(KERMANY_CUES):
            res = outer_probe(x_ker, cues_kermany[:, c], kermany_folds, fm.stream(42, NS_SHUFFLE, m_index, c, 1))
            probe_rows.append(dict(model=arm, set="Kermany 5,000 (patient-grouped folds)", cue=cue, **res,
                                   class_mean_r2=""))
        log(f"  {arm}: probes done [{time.perf_counter() - start:.0f} s]")

        # ---- step 2, remove and re-score, fold by fold; every round, cue and matched control
        locked_hits = hits_for(d, arm)
        cue_hits = {r: {} for r in range(1, MAX_ROUNDS + 1)}
        control_hits = {r: [dict() for _ in range(CONTROL_REPEATS)] for r in range(1, MAX_ROUNDS + 1)}
        stop_round, still_decodable = {}, {}
        for f, episodes in episodes_by_fold.items():
            fit = folds != f
            x_fit0, y_fit = x_dev[fit], cues_dev[fit]
            centred = x_fit0 - x_fit0.mean(axis=0)
            basis = np.zeros((x_all.shape[1], 0))
            for r in range(1, MAX_ROUNDS + 1):
                x_fit = project_out(x_fit0, basis)
                model, inner = Ridge(x_fit), InnerCV(x_fit)
                directions = np.column_stack([model.coef(y_fit[:, c], inner.best_alpha(y_fit[:, c]))[0]
                                              for c in range(len(CUES))])
                basis = extend_basis(basis, directions)
                projected = ev.Features(project_out(x_all, basis), feats.index)
                for key, h in hits_for(d, arm, projected, episodes).items():
                    cue_hits[r][key] = h
                after = InnerCV(project_out(x_fit0, basis))
                checks = [decodable(after, y_fit[:, c], fm.stream(42, NS_SHUFFLE, m_index, c, 2, f, r))
                          for c in range(len(CUES))]
                passed = all(real <= p95 for real, p95 in checks)
                if passed and f not in stop_round:
                    stop_round[f] = r
                controls = []
                for j in range(CONTROL_REPEATS):
                    ctrl = span_control(centred, basis.shape[1], fm.stream(42, NS_CONTROL, m_index, f, r, j))
                    controls.append(variance_share(centred, ctrl))
                    for key, h in hits_for(d, arm, ev.Features(project_out(x_all, ctrl), feats.index), episodes).items():
                        control_hits[r][j][key] = h
                round_rows.append(dict(model=arm, fold=f, round=r, directions=basis.shape[1],
                                       cue_variance_removed=variance_share(centred, basis),
                                       control_variance_removed_mean=float(np.mean(controls)),
                                       control_variance_removed_min=float(np.min(controls)),
                                       control_variance_removed_max=float(np.max(controls)),
                                       **{f"heldout_r2_{cue}": real for cue, (real, _) in zip(CUES, checks)},
                                       **{f"shuffled_p95_{cue}": p95 for cue, (_, p95) in zip(CUES, checks)},
                                       all_cues_at_or_below_baseline=passed))
            if f not in stop_round:
                stop_round[f], still_decodable[f] = MAX_ROUNDS, True
        log(f"  {arm}: removal done, stopping rounds {stop_round} [{time.perf_counter() - start:.0f} s]")

        locked_macro = per_draw_macro(locked_hits, totals)
        for r in range(1, MAX_ROUNDS + 1):  # descriptive: every fold at round r
            cue_macro = per_draw_macro(cue_hits[r], totals)
            ctrl_macro = [per_draw_macro(control_hits[r][j], totals) for j in range(CONTROL_REPEATS)]
            for column in COLUMNS:
                change = float((cue_macro[column] - locked_macro[column]).mean())
                ctrl = [float((m[column] - locked_macro[column]).mean()) for m in ctrl_macro]
                result_rows.append(dict(model=arm, rounds=f"round {r} (all folds)", K=column, primary=False,
                                        change=change, control_p05=float(np.percentile(ctrl, 5)),
                                        control_p95=float(np.percentile(ctrl, 95)), word="", note=""))
        # primary: each fold at its own stopping round, against the matched control of the same rounds
        stop_cue = {key: cue_hits[stop_round[key[0]]][key] for key in locked_hits}
        stop_ctrl = [{key: control_hits[stop_round[key[0]]][j][key] for key in locked_hits}
                     for j in range(CONTROL_REPEATS)]
        cue_macro = per_draw_macro(stop_cue, totals)
        ctrl_macro = [per_draw_macro(h, totals) for h in stop_ctrl]
        flagged = bool(still_decodable)
        for column in COLUMNS:
            change = float((cue_macro[column] - locked_macro[column]).mean())
            ctrl = [float((m[column] - locked_macro[column]).mean()) for m in ctrl_macro]
            result_rows.append(dict(model=arm, rounds="stopping round per fold: " +
                                    ", ".join(f"fold {f} {r}" for f, r in sorted(stop_round.items())),
                                    K=column, primary=True, change=change,
                                    control_p05=float(np.percentile(ctrl, 5)), control_p95=float(np.percentile(ctrl, 95)),
                                    word="" if flagged else band_word(change, ctrl),
                                    note="cue still decodable after 5 rounds" if flagged else ""))

        # descriptive: directions fitted on Kermany (width, height, aspect ratio), one round, span control
        ker_model, ker_inner = Ridge(x_ker), InnerCV(x_ker)
        ker_basis = orthonormal(np.column_stack([ker_model.coef(cues_kermany[:, c], ker_inner.best_alpha(cues_kermany[:, c]))[0]
                                                 for c in range(len(KERMANY_CUES))]))
        ker_centred = x_ker - x_ker.mean(axis=0)
        ker_macro = per_draw_macro(hits_for(d, arm, ev.Features(project_out(x_all, ker_basis), feats.index)), totals)
        ker_ctrl = []
        for j in range(CONTROL_REPEATS):
            ctrl = span_control(ker_centred, ker_basis.shape[1], fm.stream(42, NS_CONTROL, m_index, 9, 1, j))
            ker_ctrl.append(per_draw_macro(hits_for(d, arm, ev.Features(project_out(x_all, ctrl), feats.index)), totals))
        for column in COLUMNS:
            ctrl = [float((m[column] - locked_macro[column]).mean()) for m in ker_ctrl]
            result_rows.append(dict(model=arm, rounds="Kermany-fitted directions, one round (descriptive)", K=column,
                                    primary=False, change=float((ker_macro[column] - locked_macro[column]).mean()),
                                    control_p05=float(np.percentile(ctrl, 5)), control_p95=float(np.percentile(ctrl, 95)),
                                    word="", note=f"cue variance removed in Kermany features "
                                                  f"{variance_share(ker_centred, ker_basis):.4f}"))
        log(f"  {arm}: all done [{time.perf_counter() - start:.0f} s]")

    write_csv(OUT / "P12_probe.csv", probe_rows)
    write_csv(OUT / "P12_rounds.csv", round_rows)
    write_csv(OUT / "P12_removal.csv", result_rows)
    meta = dict(rule="P12 (protocols.md, commit ed5681a)", limits=P12_LIMITS, attempt=ph.ATTEMPT,
                kermany_images=len(kermany_paths), kermany_patient_ids=len(ids), development_images=len(dev_paths))
    (OUT / "P12_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return dict(meta=meta, probe=probe_rows, rounds=round_rows, removal=result_rows)


TABLES = HERE / "docs" / "report" / "fm_v1_paper" / "tables_dec"  # the paper's tables/ folder is frozen
NAMES = {"MIRAGE": "MIRAGE", "DINOv2": "DINOv2", "Inception": "Inception-v3", "RETFound": "RETFound"}
CUE_NAMES = {"log_width": "log width", "log_height": "log height", "aspect_ratio": "aspect ratio",
             "border_share": "border share"}


def signed(x: str | float, places: int = 3) -> str:
    v = float(x)
    return f"{'+' if v > 0 else '$-$' if v < 0 else ''}{abs(v):.{places}f}"


def read_rows(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_tables() -> list[Path]:
    """The P11 and P12 tables for main.tex, formatted from the committed CSVs (no number is computed here)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    k_name = lambda k: "mean" if k == "mean" else f"$K={k}$"
    head = "% generated by fm_posthoc_dec.py tex from results/fm_v1/posthoc_dec/ (formatting only)\n"
    p11 = [head, "\\begin{tabular}{@{}llrrrrrl@{}}\n\\toprule\n",
           "Size-only minus & $K$ & Mean & SD & 5th pct & 95th pct & Draws $>0$ & Word \\\\\n\\midrule\n"]
    for r in read_rows("P11_paired_size_minus_model.csv"):
        arm = r["comparison"].removeprefix("size-only minus ")
        p11.append(f"{NAMES[arm]} & {k_name(r['K'])} & {signed(r['mean'])} & {float(r['sd']):.3f} & {signed(r['p05'])} & "
                   f"{signed(r['p95'])} & {r['above']} & {r['word'] or '--'} \\\\\n")
    p11.append("\\bottomrule\n\\end{tabular}\n")
    probe = [head, "\\begin{tabular}{@{}lllrrrr@{}}\n\\toprule\n",
             "Model & Images & Cue & $R^2$ & Shuffled mean & Shuffled 95th & Disease alone \\\\\n\\midrule\n"]
    for r in read_rows("P12_probe.csv"):
        images = "development (124)" if r["set"].startswith("development") else "Kermany (5,000)"
        cls = f"{float(r['class_mean_r2']):.3f}" if r.get("class_mean_r2") else "--"
        probe.append(f"{NAMES[r['model']]} & {images} & {CUE_NAMES[r['cue']]} & {float(r['r2']):.3f} & "
                     f"{signed(r['shuffled_mean'])} & {signed(r['shuffled_p95'])} & {cls} \\\\\n")
    probe.append("\\bottomrule\n\\end{tabular}\n")
    removal = [head, "\\begin{tabular}{@{}lllrrrl@{}}\n\\toprule\n",
               "Model & Directions & $K$ & Change & Control 5th & Control 95th & Word \\\\\n\\midrule\n"]
    for r in read_rows("P12_removal.csv"):
        if r["primary"] == "True":
            kind = "rare, stopping round"
        elif r["rounds"].startswith("Kermany"):
            kind = "Kermany, one round"
        else:
            continue
        removal.append(f"{NAMES[r['model']]} & {kind} & {k_name(r['K'])} & {signed(r['change'], 4)} & "
                       f"{signed(r['control_p05'], 4)} & {signed(r['control_p95'], 4)} & "
                       f"{(r['word'] or r['note'] or '--') if r['primary'] == 'True' else '--'} \\\\\n")
    removal.append("\\bottomrule\n\\end{tabular}\n")
    rounds = [head, "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n",
              "Model & Round & Directions & Variance removed (cue) & Variance removed (control) & Folds stopping \\\\\n"
              "\\midrule\n"]
    rows = read_rows("P12_rounds.csv")
    first_pass = {}
    for r in rows:
        if r["all_cues_at_or_below_baseline"] == "True":
            first_pass.setdefault((r["model"], r["fold"]), int(r["round"]))
    for arm in demo.ARMS:
        for rnd in range(1, MAX_ROUNDS + 1):
            these = [r for r in rows if r["model"] == arm and int(r["round"]) == rnd]
            stopping = sum(1 for (m, f), s in first_pass.items() if m == arm and s == rnd)
            rounds.append(f"{NAMES[arm]} & {rnd} & {np.mean([int(r['directions']) for r in these]):.0f} & "
                          f"{np.mean([float(r['cue_variance_removed']) for r in these]):.3f} & "
                          f"{np.mean([float(r['control_variance_removed_mean']) for r in these]):.3f} & {stopping} \\\\\n")
    rounds.append("\\bottomrule\n\\end{tabular}\n")
    out = []
    for name, lines in (("p11_paired.tex", p11), ("p12_probe.tex", probe), ("p12_removal.tex", removal),
                        ("p12_rounds.tex", rounds)):
        (TABLES / name).write_text("".join(lines), encoding="utf-8", newline="\n")
        out.append(TABLES / name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", choices=("p11", "p12", "tex"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.analysis == "tex":
        for path in write_tables():
            print("wrote", path.relative_to(HERE))
        return
    d = demo.open_demo()
    try:
        out = run_p11(d) if args.analysis == "p11" else run_p12(d)
    finally:
        d.folder.cleanup()
    print(json.dumps(out["meta"], indent=1))


if __name__ == "__main__":
    main()
