# Our study protocol, in plain words

**This is the one page to read and to keep current.** It states the study as it stands after
every amendment. The binding texts are
[`docs/research/FM_PROTOCOL.md`](docs/research/FM_PROTOCOL.md) (v1.0, frozen 5 November 2026,
SHA256 `4e8df8d9…c5df`) and its dated amendments in
[`docs/research/FM_AMENDMENTS.md`](docs/research/FM_AMENDMENTS.md) (A1, A2, A3). If this page and
those two files ever disagree, **they win** and this page gets fixed.

Status on 27 November 2026: the input lock was made on 13 November and its hashes deposited on
Zenodo (doi:10.5281/zenodo.24206472) before any score. **All pre-specified scores were computed
on 14 November**; the nominee is MIRAGE. The results are summarised in
`docs/report/2026-11-14_weekly_report.tex`. P0–P10, G1, R2 and the Phase-1 controls E1–E4 (mentor,
20 Nov; E2f dropped) are done, and the files of record were **frozen on 22 November**
(`results/fm_v1/phase1_freeze.json`). The paper's tables and figures joined the freeze on
**27 November** (step 2); the write-up continues to **delivery 3 Dec**, and Phase 2 may start. Fine-tuning is not part of this study.

## 1. The question

How well do frozen, off-the-shelf image encoders tell five rare retinal diseases apart from
OCT scans when we only have a few labelled examples per disease? And do they wrongly call
normal scans from other hospitals "rare disease"?

- **Five-way task:** CSC, MH, MacTel, Stargardt, RP.
- **Companion audit:** a nine-way classifier (4 common Kermany classes + the 5 rare ones) that
  measures the *false-rare rate* (FRR): how often a truly NORMAL scan is labelled as a rare disease.
- This is a **descriptive comparison** of checkpoints. We do not claim why one model wins, or
  anything clinical.

**Where it sits.** Yoo et al. (2021) trained a nine-way classifier on every rare image plus
generated ones and tested it on 22 rare images. MIRAGE (2025) compared the same kinds of encoder
we use, but with classifiers trained on each full dataset. Sun et al. (2024) already drew
five-way K-shot tasks (K = 1, 3, 5) from the same rare images, with a trained network. What this
study adds (narrowed 19 Nov; A3's table is kept as written): a **pre-registered,
shortcut-audited evaluation of frozen foundation models** on this public rare-OCT benchmark.
Frozen encoders at 1 to 16 images per disease on identical supports, how often normal scans
from other sources are called rare, and what image size and source alone explain. Lam's
positioning, to be confirmed by the mentor at the 23 Nov review.

## 2. What we compare

| Model | Role |
|---|---|
| RETFound (Nature OCT) | FM candidate, trained on retinal images |
| MIRAGE-Base (OCT only) | FM candidate, trained on retinal images |
| DINOv2-Base | FM candidate, trained on everyday images |
| Inception-v3 (Keras, ImageNet) | Reference only, never the winner: the model of Yoo et al. and of our replication |

All encoders stay frozen: no fine-tuning, no adapters, no augmentation, no GAN images. There is
no fallback model (A3): a model that fails its pilot twice is reported as unavailable.

## 3. Data

- `data/manifest.csv` never changes: 84,630 images (74,082 train, 9,526 validation, 1,022 test).
- Rare development images: 27/26/25/19/27 = **124** (CSC/MH/MacTel/Stargardt/RP).
- Legacy rare test images: 5/5/4/4/4 = **22**. These were inspected in earlier work, so the test is
  not "blind"; we say so in the paper. They are a seed-42 random draw (`stage0_manifest.py`) that
  matches Yoo et al.'s test counts only; which 22 images Yoo et al. used is not known, so the paper
  says "a hold-out matching their class counts", never "their test set".
- Provenance (found 18 Nov, file identity only): Mendeley btv6yrdbmv version 1 (27 Mar 2020)
  holds 119 images, the paper's total; version 2 (29 Oct 2020), which we use, holds 146: the 118
  version 1 files kept unchanged plus 28 files new to version 2 (27 new file names and a different
  picture under the old name MacTel/20.PNG; count corrected 19 Nov). 21 of the 22 hold-out
  images are in version 1; RP/20.PNG is an addition. Mapping:
  `results/fm_v1/posthoc/pre_rule/2026-11-18/v1_to_ours.csv`. The paper text gives Stargardt 15+4
  and RP 12+4, the version 1 folders RP 19 and Stargardt 16 (as does Sun et al. 2024; version 2
  holds RP 31 and Stargardt 23): per-class names for
  these two carry a footnote; macro recall is unaffected.
- Layout: the locked geometry summary (`reports/geometry/MIRAGE/geometry_summary.csv` in the
  results archive; A2 border rule: flat edge rows, grey range ≤ 8) gives a median border share per
  rare class of 0.34–0.50 among development images and 0.22–0.56 among hold-out images, and 0 (at
  most 0.002) per class for Kermany, OCTID and OCTDL (corrected 19 Nov; first written 0.34–0.56). Counted per image on 18 Nov (pre
  rule, `rare_layout.csv` in the same folder): 126 of the 146 rare images have a dark flat border
  covering at least 25% of the image, mostly bands above and below the scan. Image geometry,
  no model involved.
- External images, used only as test queries (A1):

| Source | Images | Used for |
|---|---|---|
| OCTID NORMAL, OCTDL NORMAL | 206; 332 | False-rare rate |
| OCTID CSR (scored as CSC), OCTID MH | 102; 102 | Agreement with OCTID's published labels |
| OCTDL MH | 39 | Agreement with OCTDL's published labels |

External rare results measure agreement with those datasets' labels. They are exploratory and
are not clinically confirmed transfer.

## 4. Metrics and baselines

**Main metric: macro recall** on the five-way task. For each disease, the share of its test
images classified correctly; then the plain average of the five shares. Every disease counts
equally, however many images it has. Guessing gives 0.20. MIRAGE calls the same number
"balanced accuracy", and it is the average of the per-class rates in Yoo et al.'s Table 4.
We report it for K = 1, 2, 4, 8 and as their mean. No single K is the primary one (A2).

**Main comparison:** each model's macro recall minus Inception-v3's, on exactly the same
support images and test images.

**Other metrics.** Five-way: accuracy, per-class recall, confusion counts. Nine-way audit:
false-rare rate, NORMAL recall, per-class recall. OCTID test: two-class macro recall (guessing
gives 0.50). Cost: seconds per image.

**Baselines**, from weakest to strongest:

| Baseline | What it tells us |
|---|---|
| Chance (0.20, or 0.50 two-way) | Below this, the model is worse than guessing |
| Size-only reference | What image width and height alone achieve. A model at or below it has not shown that it reads the retina |
| Inception-v3 (ImageNet) | The previous study's model, given the same K images |
| DINOv2 | A general-purpose model, beside the two retina-specific ones |

Yoo et al.'s published accuracy is not a baseline here: their classifier saw every rare
training image plus generated ones, ours sees K per class. We do not report AUROC, kappa, MCC
or RCI; the reasons are in amendment A3.

**What goes where in the paper (A3).** Main text: the five-way development curves with the
size-only reference and the nomination; the false-rare rate by source; the legacy 22 with exact
counts; the OCTID two-way test last, as exploratory. Supplement only: the logistic probe, output
shares on external rare images, per-class nine-way intervals, full confusion counts. Everything
is released, favourable or not.

## 5. How one run works

1. **Screen for duplicates.** Fingerprint the 146 rare images: identical files, identical pixels,
   and near-duplicates (a 64-bit difference hash, distance ≤ 4). Linked images form one group, so
   they never sit on both sides of a split. No pair was flagged among the 146.
2. **Make folds.** Five fixed folds per class from a fixed random stream (seed 42). Every class
   needs at least 10 groups, or the whole selection step stops.
3. **Draw supports.** For K = 1, 2, 4, 8 labelled images per class, draw 100 paired support
   sets. Every model sees exactly the same images.
4. **Time the models and lock.** Each model is timed on 100 images and must give the same output
   twice (one retry allowed). Then rosters, episodes, models, code and these rules are hashed into
   the **input lock**, before any score.
5. **Extract features** for the study images and the external images. External images that look
   like a locked image are removed automatically; nobody reviews pairs (A3).
6. **Classify.** Primary: cosine prototypes (normalise each support, average, normalise again,
   pick the closest class). Secondary: a fixed logistic probe on the first 25 draws.
7. **Nominate one FM** from development folds only. Score = per-class recall pooled over folds,
   averaged over classes, then over K and draws. Every FM within 0.02 of the best counts as tied;
   the fastest of those wins, by the timings in the lock. At least two FMs must finish, or there
   is no winner.
8. **Report.** Only after the nominee is sealed: the 22 legacy test images (K = 1, 2, 4, 8, and 16
   if every class has 16 groups), the nine-way FRR for Kermany, OCTID and OCTDL **separately**
   (Kermany's headline uses the 169 test images whose patients are not in the fitting set), and
   the external rare images.

**Spread:** we report mean, SD and 5th–95th percentiles over support draws. These describe
variability for *these* images, not confidence intervals for new patients. Only the nine-way
rates carry 95% intervals. No p-values.

Steps 1 to 5 run in `colab_fm.ipynb` (one GPU session, no labels read). Steps 6 to 8 run in
`colab_fm_evaluate.ipynb` (CPU). The runner follows
[`docs/research/FM_FIRST_RUN_GUIDE.md`](docs/research/FM_FIRST_RUN_GUIDE.md).

## 6. Rules everyone follows

- **No outcome-driven changes.** Any change to the method needs a dated amendment *before* the
  lock. Never re-pick models, folds or settings after seeing results.
- **Lock before scoring.** The code refuses to score without the lock and refuses to report
  before the nominee is sealed.
- **Failures are reported, never hidden.** A model that cannot load is "unavailable", not "bad".
- **Data is read-only.** Never edit `data/manifest.csv` or anything in `data/raw`, and never run
  `stage0_manifest.py --force`.
- **Nothing private in the repo.** No model weights, raw images, or Hugging Face tokens. Tokens live
  only in Colab Secrets. The repository stays public until extraction has finished.
- **Code reaches Colab only through GitHub.** Work on a branch and open a pull request; never commit
  to `main` directly.

## 7. What only Lam does

| When | What |
|---|---|
| Before the Colab session | Say "push". This accepts the text of A3 and records that Lam has read this page, limits included; it stands in for the protocol walkthrough and the risk acknowledgement that were still open |
| After `colab_fm.ipynb` | Check and approve the input-lock SHA256 in writing |
| Before any score | Deposit `lock-hashes-<attempt>.txt` on OSF or Zenodo, or email it to the mentor and team first |
| In `colab_fm_evaluate.ipynb`, Step 6 | Read the nomination, then allow reporting |
| After extraction | Tighten the `octfsl` Drive sharing; make the repository private if wanted |
| Any time before the lock | Change a rule, by a dated edit of `FM_AMENDMENTS.md` |

## 8. Timeline (Bangkok time)

| Stage | Dates | Output | Status on 15 Nov |
|---|---|---|---|
| S1 | 5–11 Nov | Proposal paper | Done |
| S2 | 12–14 Nov | Final pilots, input lock, extraction (`colab_fm.ipynb`) | Done 13 Nov: attempt `final-20261113T170804Z`, run by Lam on an L4, code `2f48654`; input-lock SHA256 `239838279b77bb37211398a016c1c766273a35f5a06649b31f5cd97f562c001c`; four arms available, every repeat check exact on the first sequence; OCTID 410 and OCTDL 371 external queries, none excluded. Checked on the laptop 14 Nov. Hashes deposited on Zenodo (doi:10.5281/zenodo.24206472, created 13 Nov 19:53 UTC); Lam's approval recorded 14 Nov 09:11 UTC, before the first score |
| S3 | 15–19 Nov | Development runs; **nominee sealed by 19 Nov** | Done 14 Nov: nominee **MIRAGE** (SHA256 of the file `nomination_binding.json`: `1738f7dec61526651511221a6d6723cd37e76e8accd0f05e09bba45569b1d82e`; the `binding_sha256` written inside it: `00891271d84e44dfd807ccd540742d046b27483337b50e83cab4dbd8a18406f7`). Evaluate notebook needed the locked Python 3.13.16 (commit `56fcb52`) |
| S4 | 20–23 Nov | Legacy and external reporting | Done 14 Nov: `evaluation/results-20261114T093033Z.zip` on Drive (SHA256 `c963b1d7298c28f8151769d8d29cf98538ce0897582f57ff2ee867c76351b25f`). Summary in the 14 Nov weekly report |
| S5 | 15–27 Nov | Figures, tables, agreed post-hoc analyses (labelled) and the Phase-1 controls E1–E4; everything frozen 27 Nov | Started 15 Nov: P0–P9, G1 done 18 Nov; R2 done 20 Nov; numbers frozen 22 Nov, tables and figures 27 Nov (change log) |
| S6 | 28 Nov–3 Dec | Final write-up; evidence audit 1 Dec, PDF freeze 2 Dec, delivery 3 Dec | Draft sections exist (19 Nov) |

On 19 November Lam brought delivery forward to 30 November; on 20 November, after the mentor's
second feedback, Lam set it back to **3 December** so that one paper holds the locked results and
the Phase-1 controls. The calendar below is the binding one.

**Pull-forward rule (Lam, 19 Nov).** Dates in the calendar are the latest dates. When a stage
finishes early, the next one starts at once. **Work runs in parallel (Lam, 19 Nov):** Lam does the
slow steps (Colab runs, blind reviews) at once; the agents verify, analyse and draft at the same
time; the mentor gives feedback whenever it comes and is not a gate. The gates that stay: a rule
is committed and pushed before its numbers; no new analysis rule is added after the Phase-1 rules
are pushed (target 21 Nov); mentor feedback that arrives after the freeze changes wording only,
never a number; Phase 2 work starts as soon as the numbers are frozen, and its results stay out of
this paper except the labelled next-phase paragraph.

### Plan for S5 and S6 (version 2, 16 November; revised after the mentor's answers)

Version 1 (15 Nov) followed three checks: recall per disease, a two-model ensemble, and a review of
possible add-ons by three other models. Version 2 is an Opus 5.5 draft, rebutted by Fable 5.2 and
checked against `FM_AMENDMENTS.md`. Nothing below changes a locked number, the nominee or A3's
placement table. **This version may change once more after the mentor answers Q1–Q8;** each
change gets a dated line under "Changes" at the end of this subsection.

**Remaining gaps, and what we do about each.**

| Gap | Addressed by | What stays open |
|---|---|---|
| The 22 hold-out images are our own seed-42 sample, and no image has a patient ID | P1; hold-out wording (W3) | Independence cannot be tested with these images |
| Image size alone scores 0.57 (development) and 0.62 (hold-out) | P4, P3 | Every model resizes its input, so size marks where an image came from; reshaping cannot remove that |
| The comparison with Yoo et al. is between different kinds of classifier | P2, P6 | Which 22 images they tested on |
| Recipes: RETFound has no published frozen result; MIRAGE stretches each image's contrast | A GPU check on the 389 rare images, only if the mentor asks (Q2, Q4) | How the models behave when fine-tuned |
| External labels were not checked by a clinician | P3 (do the two macular-hole labels agree?) | Needs a clinician (Q5) |
| MIRAGE calls only 26 of 332 OCTDL normal scans normal | P5 | Probably stays a stated limitation |
| Spread over draws is not a confidence interval; zero counts have no bound | P1 | Patient-level uncertainty |
| MIRAGE is not the best model for macular hole | P0, P7 | No ensemble gain on the hold-out |
| Pretraining overlap with our test sources (W1, checked 16 Nov in the papers' data lists) | RETFound: Kermany yes (109,309 images, the whole release), OCTID and OCTDL no. MIRAGE: none (in-house Vienna data, Cirrus and Spectralis; includes unlabelled CSC, MacTel, MH and Stargardt scans). Inception-v3: ImageNet. DINOv2: web-scale, cannot be excluded | Whether our 169 Kermany test normals are among RETFound's 109,309 (likely, unchecked); ImageNet and LVD-142M content |
| The post hoc scripts are outside the repository and untested | W2 | — |

**Rules for every post hoc analysis.**

1. *Rules before numbers.* Before P1 runs, Lam either commits and pushes this subsection or puts
   the SHA256 of `protocols.md` in the email to the mentor. P0 and P7 were computed on 15 November,
   before this step, so they are labelled "rule fixed after first look".
2. *Placement.* A post hoc result never takes the place of a result A3 puts in the main text. All
   post hoc results sit under one dated "post hoc" heading. Where A3 says "supplement only"
   (logistic probe, full confusion counts), the post hoc version goes there too. Lam decides any
   other placement, with the mentor.
3. *Everything is released,* favourable or not (A1 rule 6), including analyses that fail a gate.
4. *Outside the protocol, stated as such.* P2 scores classifiers trained with augmented and GAN
   images, which v1 excludes; P3 uses OCTDL macular holes as examples, although A1 makes them
   query-only. Both are reported as analyses outside the locked study.

**Post hoc analyses.** Laptop only, from the locked features and results. "Always" items are
computed whatever the mentor says; "if time" items follow the drop order below.

| # | Analysis | Rule (fixed before computing, except P0 and P7) | Question | Tier |
|---|---|---|---|---|
| P0 | Recall per disease | Development, prototype, mean over K = 1–8 and draws, all four models. Computed 15 Nov: MIRAGE CSC/MH/MacTel/Stargardt/RP 0.71/0.54/0.68/0.59/0.73; MH: DINOv2 0.61, Inception-v3 0.62 | — | Always |
| P1 | Exact bounds and leave-one-image-out | Clopper–Pearson 95% bounds for every nine-way count; OCTDL counts flagged as clustered (332 images from 110 patients). MIRAGE minus Inception-v3, mean macro recall over K = 1–8, recomputed with each of the 22 hold-out images left out, and with each of the 124 development images left out of the queries; report the smallest and largest value of each | Q7, Q1 | Always |
| P2 | October's trained classifiers on OCTID and OCTDL | The three heads `results/stage3_{none,basic,gan}/head.npz`, unchanged. Gate 1: they reproduce 17, 18 and 19 of the 22 hold-out images on the locked Inception-v3 features. Gate 2: the external lock records the same Inception-v3 recipe as the locked arm (`fm_extract.py` uses the `stage3_classifier.py` loader). Check the class order in each head first. A failed gate is reported, not fixed | Q3 | If time |
| P3 | Clinic-to-clinic macular-hole test | Examples from OCTID MH and NORMAL, queries from OCTDL MH and NORMAL, then the reverse. K = 1, 2, 4, 8; 100 draws, seed 42; cosine prototypes; two-way macro recall (chance 0.50); all four models. OCTDL examples: at most one image per patient per class. OCTDL queries reported per image and per patient (MH 39 images, 28 patients). Called "agreement between two macular-hole labels", never transfer | Q1, Q5 | Always (raised 16 Nov) |
| P4 | Size-right against size-wrong | Development queries split by whether the size-only rule names them correctly in the same episode; recall per model in each group. A class with no query in a group in an episode is left out of that episode's average; report how many episodes each class enters. A description, not proof | Q2 | If time |
| P5 | Normal-scan audit | Always: for every normal scan in the nine-way audit, the class it receives and the gap between its top two scores, per model and source. If time: a "not sure" cut-off per model, set at the gap below which 5% of the 169 patient-disjoint Kermany normals fall (about 8 scans, so coarse), applied unchanged to OCTID and OCTDL. The Kermany row is calibration; only OCTID and OCTDL rows are results. Normal recall is reported beside the false-rare rate, never in its place | Q6 | Always / if time |
| P6 | Prototypes against the logistic probe | A table from the locked run; no new computation. Supplement, as A3 fixes for the logistic probe | Q3 | Always |
| P7 | MIRAGE + DINOv2 ensemble | Per model and query, z-score the class cosines, add with equal weight, take the largest (rule fixed 15 Nov, before computing, but chosen after P0 showed the MH weakness). Computed 15 Nov: development 0.695 against 0.650; hold-out 0.718 against 0.722. Three-model version beside it. One supplement line, never called a result: the protocol forbids a classifier added to improve a model | — | Always |
| P8 | CSC against MH on development images | Locked development episodes, K = 1, 2, 4, 8, 100 draws, all four models; CSC and MH queries only; the two-way prediction is the larger of the CSC and MH cosines, ties to CSC (the rule of A2 A-1). Two-class macro recall per K and mean; MIRAGE minus Inception-v3 paired over draws; the size-only rule restricted the same way beside it. Purpose: the fair comparator for the OCTID two-way test, where MIRAGE leads Inception-v3 by only +0.03 | Q2 | Always (added 16 Nov) |
| P9 | Rare against normal, with no cut-off | Locked nine-way prototype scores, all four models. Score of a scan = its largest cosine to the five rare classes minus its largest cosine to the four common classes. AUROC (Mann–Whitney, ties count one half) of rare against normal scans in three sets: OCTID CSC and MH (each, and together) against OCTID NORMAL, same clinic, image units (no patient IDs); OCTDL MH against OCTDL NORMAL, same clinic, patient units; the legacy 22 against the 169 patient-disjoint Kermany normals, labelled "different sources: source and disease are mixed". 95% interval: 2,000 bootstrap resamples, seed 42 with stream namespace 9101, units resampled within rare and within normal; MIRAGE minus each other model paired on the same resamples. Beside each AUROC: the locked argmax point (share of rare scans called any rare, share of normals called rare, as in R1) and the rare share above the score that only 5% of that set's normals exceed (a threshold read from the test set itself, so an upper bound, never a result). If G1 runs, the same table on its padded MIRAGE and Inception-v3 features. Supplement | Q6 | Always (added 18 Nov) |
| P10 | Same-picture audit of the 146 rare images | Yoo et al. took the rare images from web searches (section 2.1 of their paper), so the risk is one published picture, or slices of one case report, on both sides of a split. Three steps, laptop only, raw data read-only. (1) Provenance: map each released file to the source links in Yoo's supplementary material where possible; record per file whether a link names an image, a figure, a case or only a publication; a shared publication alone never counts as a shared patient. (2) Screen: every pair of the 146 images, across labels, scored by crop-robust keypoint matching (OpenCV SIFT, Lowe ratio 0.75, RANSAC homography; score = inlier count) on greyscale images. The cut-off is the largest inlier count seen in 2,000 random rare–Kermany pairs (different sources, certain negatives); its recall is measured on synthetic positives (each rare image re-cropped to 70–90% of each side, rescaled by 0.5–1.5 and saved as JPEG quality 70; seed 42, stream namespace 10101) and reported. (3) Review: Lam sees, in random order and blind to label, split and score, every pair at or above the cut-off (if more than 60, the 60 highest, and the total is reported), the 30 highest-scoring pairs, every pair sharing a source link, 10 synthetic positives and 10 random low-score pairs as decoys; each pair is marked "same picture", "same case, other slice", "different" or "unsure". Sensitivity, beside the locked numbers and never replacing them: development macro recall (prototype, locked episodes, all four models, mean over K = 1–8) recomputed without each query that shares a "same picture" or "same case" mark with a support of its episode, and again counting "unsure" as a match; hold-out recall recomputed without each hold-out image so marked against any development image. Wording if nothing is found: "no same picture found by this screen", never "no shared patients" | Q1 | Always (added 18 Nov) |
| G1 | Pad-to-square input check | One GPU session, MIRAGE and Inception-v3 only (the two models that squash images to a square). Each image is padded with black (0) to a square around its centre, then given to the model's own locked transform; nothing else changes. Re-extract every image those two arms used (rare 146, Kermany fitting and test, OCTID, OCTDL); score with the locked episodes and the locked nine-way roster. Report development macro recall, hold-out counts, the size-only comparison and OCTDL normal destinations, beside the locked numbers. A labelled sensitivity check outside A2 A-11; it never replaces a locked result. New code only: no hashed `fm_*.py` file is edited | Q2, Q4, Q6 | Lam approved 16 Nov; runs after rule 1 |

| R2 | Development spread over draws | Section 5 promises mean, SD and 5th–95th percentiles over support draws; the locked evaluate notebook wrote development means only. From the locked development prototype cells of all four arms: per (K, draw), macro recall over the 124 queries with the five folds pooled (the nomination's unit); per K = 1, 2, 4, 8 and the K mean (A2 B-1): n, mean, SD, 5th and 95th percentile over the 100 draws (`fm_evaluate.draw_summary`); each FM minus Inception-v3 paired on the same draw, same summaries. Gate: every arm's per-K mean equals its `nomination.json` k_score within 1e-9, otherwise nothing is reported. Label: "pre-specified quantity (section 5), computed 19 Nov after the results were known". Table 1 of the main text | Q7 | Always (added 19 Nov) |
| P11 | Paired size-only against each model (approved by Lam 1 Dec; examiner W1) | Development only: the locked 2,000 episodes (5 folds × K = 1, 2, 4, 8 × 100 draws), opened through `fm_posthoc.Study` (every archive checked against its pinned SHA256). Calls: each model's locked prototype call (`fm_demo.arm_calls`) and the size-only rule's call (`fm_demo.size_calls`) for every query. Gate: every arm's per-K means and K mean equal `nomination.json` and `size_only_reference.csv` within 1e-9 (the R2 gate), otherwise nothing is reported. Quantity: per (K, draw), macro recall with the five folds pooled (the Table I unit) for size-only and for each model; d = size-only minus model; a draw's K mean is the mean of its four per-K values (A2 B-1). Over the 100 draws: mean, SD, 5th and 95th percentile (`fm_evaluate.draw_summary`, numpy linear) and the counts of draws with d > 0, d = 0 and d < 0. A spread over support draws, never a confidence interval, as in E1 and R2. Primary: size-only minus MIRAGE at K = 1 and on the K mean. Words fixed now: "size-only ahead" if the 5th percentile is above 0, "MIRAGE ahead" if the 95th percentile is below 0, otherwise "not separated". Size-only minus DINOv2, Inception-v3 and RETFound, and K = 2, 4 and 8, are descriptive and get no word. The hold-out is not computed. Disclosure, printed with every P11 number: the rule was written on 1 Dec after the Phase-1 results, after the examiner's informal paired check of 29 Nov (never quoted), and after the demo page of 30 Nov had shown both arms' per-draw values with the same draw ringed. Label: "rule fixed after first look", as P0 and P7. No report, deck, guide or Q&A wording changes until Lam approves the result, after the examiner has checked it. Code: the new file `fm_posthoc_dec.py`; outputs in the new folder `results/fm_v1/posthoc_dec/` (the frozen `results/fm_v1/posthoc/` is untouched) | Examiner round 5 | Lam approved 1 Dec; committed before any P11 number |
| P12 | Cue probe and removal (approved by Lam 1 Dec with two fixes: variance-matched control, stopping rule; examiner W2) | Do the frozen features carry image size and border, and does development recall survive without those directions? Cues of each original file, from the locked `geometry.csv` (`fm_posthoc.locked_geometry`): log width, log height, aspect ratio (width / height) and A2 border share. Features: the four models' locked cached features, as `Study.features` gives them. **Step 1, probe.** Ridge regression from the features (centred and scaled on the training part only) to each cue; the penalty is chosen from {0.1, 1, 10, 100, 1000} by an inner 5-fold split of the training part only. (a) The 124 development images, on the 5 locked folds (fit on four, predict the fifth). (b) The 5,000 cached Kermany images (five sizes: 512×496, 768×496, 512×512, 1536×496 and 1024×496; border share near 0, so no border probe), in 5 folds grouped by patient ID, assigned with `fm_core.stream(42, 15101)`. Report the cross-validated R² per model and cue, beside two baselines: the same fit with the cue shuffled within the training part (20 repeats, stream namespace 15102; mean and 95th percentile), and for (a) a class-mean predictor (each image predicted by the mean cue of its class in the training part), because size differs by class here. **Step 2, remove and re-score.** For each development fold f, fit one ridge probe per cue on the development images of the other four folds, never on fold f, whose images are the queries of fold f's episodes; the penalty is chosen as in step 1. The four coefficient vectors, mapped to the raw feature space and orthonormalised, are the cue directions. Project them out of every raw feature (x − DDᵀx, after Ravfogel et al. 2020). **Rounds and stopping rule (fixed now).** Repeat the fit and the removal on the already-projected features. After each round, measure each cue's held-out probe R² inside the fitting images (5-fold inner split: fit on four parts, predict the fifth) and its shuffled baseline on the same images and round (20 repeats). Stop at the first round after which every cue's held-out R² is at or below the 95th percentile of its shuffled baseline, or after 5 rounds, whichever comes first; the stopping round is set per model and fold by this rule alone. Then rerun the locked prototype evaluation on fold f's locked episodes with every feature projected. Report per model, per K and on the K mean (Table I unit, five folds pooled): recall after removal minus locked recall, as a mean over the 100 draws, at every round (descriptive) and at the stopping round (primary), with the stopping round per fold. **Control (required), matched in variance.** At each round, remove as many random directions as the cue directions removed so far, drawn from the span of the fitting images' centred features: random Gaussian combinations of the centred fitting feature vectors (stream namespace 15103), orthonormalised; 20 repeats per round. For every round, report the share of the fitting images' feature variance removed by the cue directions and by the control directions, so the match can be checked. Words, read at the stopping round against the matched control with the same number of directions: "drop beyond the random band" if the cue-removal mean change is below the 5th percentile of the 20 control repeats' mean changes, "rise beyond the random band" if above their 95th percentile, otherwise "within the random band". If 5 rounds pass and any cue's held-out R² is still above its baseline, print "cue still decodable after 5 rounds" beside the result and give no word. Descriptive only, no words: directions fitted on Kermany (width, height and aspect ratio only). The hold-out and the external sets are not used. Limits printed with every P12 number: linear decodability is not use; size and border differ by disease here, so removing them can also remove disease information; a drop beyond the band is evidence that cue-correlated directions carried part of the score, not a measured share. Disclosure: written 1 Dec, after all Phase-1 results and E1. Deadline: numbers checked by the examiner by the evening of 2 Dec, otherwise P12 stays out of the talk and moves to Phase 2. Code and outputs as P11 | Examiner round 5; the deck's "Not tested: do models use these cues?" | Lam approved the revised text 1 Dec; committed before any P12 number |

**P11 and P12 (1 Dec).** The plan of 19 Nov said "no new analysis rule after the Phase-1 push". Lam
lifted that for these two on 1 Dec (examiner round 5, goal 9.5/10). Both are post hoc; each rule is
committed before any of its numbers, after the results were known. They never replace a locked or
E result, and nothing reaches the report, deck, guide or Q&A before Lam approves the result.

**Reporting change R1 (16 Nov).** Wherever a false-rare rate is shown, the share of external rare images the same nine-way head calls any rare class sits beside it (OCTID CSC and MH, OCTDL MH), labelled post hoc. A low false-rare rate alone can mean the head rarely says "rare".

**Housekeeping.** W1: read the data list in the MIRAGE paper and record any overlap with our test
sources. W2: one script, `fm_posthoc.py`, with tests, holds P0 to P7; it reads the results archive
and writes only to `results/fm_v1/posthoc/`. W3: replace "their test set" in `README.md`,
`CONTEXT.md` and the paper draft with the wording of section 3. W4: section 11 items (A1 wording,
AI-use statement, code archive) and the claim ledger for the 1 December audit. W5: Lam names the
file of the final draft. `docs/report/fm_ieee/main.tex` is the delivered S1 proposal; if it is
reused, tag the proposal commit first.

**Calendar.** The laptop analyses run whatever the mentor says; the answers decide placement and
any GPU check.

| Dates | Work | Gate |
|---|---|---|
| 16 Nov | Report and email to the mentor; rule 1 (commit or hash) | Before any P1–P6 number |
| 16–17 Nov | W2 with P0, P1, P6, P8; W1 done 16 Nov; G1 code and notebook prepared | — |
| 18 Nov | Mentor's answers due; P5 (always part), P4, P3; R1 | Lam decides placement |
| 18 Nov | G1 ran on Colab (07:02 UTC) and was scored on the laptop | — |
| 19 Nov | Records and push; P10 steps 1–2 (links, SIFT screen, blind review sheet) | Push before any P10 number |
| 19–20 Nov | Draft sections (Opus, Fable, Gemini, Sol); R2 computed 20 Nov | — |
| 20–21 Nov | Phase-1 rules E1–E4 written, rebutted, pushed; E1/E3 code and notebook with a laptop dry run; P10 step 3 (Lam's blind review) and sensitivity; W3 | **No new analysis rule after the Phase-1 push** |
| 22–23 Nov | Lam runs E1 and E3 on Colab; agents run E2 and E4 on the laptop | Each rule pushed before its numbers |
| 24–26 Nov | Scoring and one verdict per experiment (Opus, Fable, Sol, Gemini); figures and tables | — |
| 27 Nov | All numbers, tables and figures frozen | — |
| 28–30 Nov | Paper reframed on reliability and generalisability; discussion, limitations, next phase; W4 | — |
| 1–3 Dec | Evidence audit (1 Dec), PDF freeze (2 Dec), delivery (3 Dec) | — |

Calendar changed 19 Nov (delivery 30 Nov) and again 20 Nov after the mentor's second feedback
(delivery 3 Dec with the Phase-1 controls).

**If time runs short,** drop in this order: P2, the P5 cut-off, P4, G1. P0, P1, P3, P5 (destinations),
P6, P7, P8 and R1 always stay. **If the mentor has not answered by 18 Nov,** Lam sends a reminder on 19 Nov;
the post hoc results then go to the supplement, and the main text keeps only the pre-specified
results.

**How the mentor's answers may change this plan.** Options for Lam, not automatic:

| Answer | Possible change |
|---|---|
| Q1: the benchmark does not support a "follow-up to Yoo et al." claim | Retitle as a frozen-encoder benchmark on the Yoo images; the Yoo comparison moves to the discussion |
| Q2 or Q4: add an input or recipe check | One GPU session on the 389 rare images, 19–21 Nov, with a dated post hoc note and Lam's go-ahead |
| Q3: "same backbone" only | Inception-v3 relabelled; P2 stays in the supplement |
| Q5: the external mappings are doubtful | Wording of the OCTID and OCTDL results changes; their placement does not (A3) |
| Q6: normal recall matters most | Normal recall shown beside the false-rare rate in the main text, labelled post hoc |
| Q7: add Yoo's metrics | Accuracy and kappa in the supplement table only |

**Not in this study** (Lam decides after 30 November; v2 can run on Colab from 1 December):

- *Letterbox removal* (decided 19 Nov): crop the flat bands from the rare images, re-extract
  MIRAGE and Inception-v3, rescore. The first v2 experiment, under its own rule.
- *Planted-cue test* (research thread, 18 Nov; Lam's choice pending): a domain's own artefact
  added to the K rare examples only, measured as false-rare calls on clean common images.

- *Fine-tuning the encoders.* Section 2 and A3 exclude it. Of the gaps above it answers only the
  open half of the recipe gap; it does not help with the hold-out, image size, external labels or
  OCTDL. It is the first experiment of the next phase, under its own protocol, in this order:
  (1) a test where image size does not predict the disease, with patient IDs if possible;
  (2) light adaptation (LoRA or the last blocks) of MIRAGE and RETFound inside the same K-shot
  episodes, settings fixed in advance; (3) full fine-tuning only if step 2 gains clearly on
  development and the gain holds on OCTID and OCTDL. The ensemble's +0.045 is a reference point,
  not a threshold: it is itself post hoc and gave nothing on the hold-out.
- Zero-shot classification from text, generated or augmented images as examples, feature maps.
- Dropped for good: feature centring (the protocol forbids it), a linear fit that removes size
  from the features, and a new trained nine-class classifier.

**Changes**

- 15 Nov: version 1.
- 16 Nov: version 2. Added P0, rules 1 to 4, tiers, the gates in P2, patient rules in P3, the
  empty-class rule in P4, per-model cut-off in P5, W4 and W5, the answer table. Not adopted from the
  Opus draft: moving external results or the false-rare rate after the answers (outcome-driven,
  section 6), dropping P3 to make room for a GPU check, moving the answer date to 19 Nov, and
  rewriting the proposal paper in place.
- 16 Nov, later: before rule 1 was met, the agents computed part of P6 while checking a list of
  few-shot methods: logistic minus prototype per K on the hold-out and development K = 4 (paired
  first 25 draws), and the same on external rare images (five-way output shares). P6 is therefore
  labelled "computed before the rules were timestamped", like P0 and P7. No other P1–P6 number
  exists.
- 16 Nov, evening: Lam asked for P8, P3, G1, R1, P5, P1, P4 and P2. Added P8, G1 and R1; P3
  raised to always; drop order changed. Rule 1 still applies before any P1–P8 or G1 number.
- 16 Nov, 17:56 (Bangkok): rule 1 met. Lam chose "commit and push"; this file (SHA256
  `2cd37c8b…6e08`) was committed alone as `1eb3964` and pushed to PR #24 before any P1–P8 or G1
  number.
- 16 Nov, after rule 1: W2 done. `fm_posthoc.py` (with `tests/test_fm_posthoc.py`) computed P0–P8 and
  R1 from the locked archives, each checked against its receipt SHA256, into
  `results/fm_v1/posthoc/` (one CSV per table, every row labelled post hoc with its date). P0 and P7
  reproduce their 15 Nov numbers. P2: both gates passed (17/18/19 of 22; same Inception recipe).
  Choices the rules left open, fixed in the code before computing: P1 bounds cover, per set and
  true class, the correct class, NORMAL, a common disease and any rare class; P3 draws use seed 42 with
  stream namespace 8101, class order NORMAL then MH; P3 per-patient recall weights each OCTDL
  patient equally; P4 episodes are the locked fold-level episodes; P5 cut-off is the 9th-smallest gap of
  the 169 (8 lie below it). G1 code and notebook (`fm_pad_extract.py`, `fm_pad_notebook.py`,
  `colab_fm_pad.ipynb`) prepared, not run; they reach Colab only after Lam says "push".
- 18 Nov: the mentor answered (17 Nov). "Rare" is now judged by labels available: about 30 or
  fewer labelled images; Lam proposed adding a share of the dataset (3–5%). OCTID CSC and MH (102
  each, 17.8% of 572) and OCTDL MH (39, 1.9% of 2,064) are therefore uncommon-class labels, used
  only as queries; their results stay (A1 rule 6) and are worded as agreement with uncommon-class
  labels. Lam added P9 (rule above) and said "commit" for G1; this commit timestamps P9 before any P9
  number. P3's placement and a hold-out leakage check are open (Opus draft, Fable rebuttal, then Lam).
- 18 Nov, later: Lam and the mentor confirmed the definition of "rare" for the project (B1). A class
  is rare when it is at most 5% of its dataset's labelled images (also say whether at most 3%), and
  few-shot when the pool its examples are drawn from holds at most 30 labelled images; both numbers
  are reported for every class. Tiers: A rare and few-shot (primary test classes); B rare, more than
  30 (examples from a fixed pool capped at 30, labelled "capped pool"); C few-shot, more than 5%
  (small datasets, never pooled with A); D common. Under it the five Yoo classes are tier A
  (development pools 19–27 images; class totals 23–32 are 0.55–0.77% of the 4,146 images the
  study used, our own subsample of Kermany plus the 146 rare images), OCTID CSC and MH are D and OCTDL
  MH is B. Problems B2–B13 of the 18 Nov ledger go to a four-model discussion (Opus 5.5, Fable 5.2,
  Astra 6.2, Sol 6.2) before Lam decides.
- 18 Nov, evening: G1 reviewed before its Colab run; no G1 number exists. No bug was found in the code
  the notebook checks out (`39c3d73`), so the notebook link pinned at `90fd4fe` stays valid. Laptop dry
  run on real rare, Kermany, OCTID and OCTDL images, each checked against its locked SHA256: Inception-v3
  through the locked loader on CPU (unpadded control within 3e-6 of the locked features, and a square
  image, which padding leaves unchanged, equally close), MIRAGE up to its locked input transform (no
  PyTorch on the laptop). On a stand-in G1 output equal to the locked features, the scoring reproduced
  the locked numbers and P9 exactly. Added, laptop only: `fm_posthoc.py g1` reads the Drive `g1/`
  archives (each checked against its receipt), adds square-image, repeat and identity checks, and
  writes `G1_comparison.md` (locked beside padded); more padding tests.
- 18 Nov, night: four-model discussion of B2–B13 (Opus 5.5, Fable 5.2, Astra 6.2, Sol 6.2; two
  rounds). Lam's decisions: audit and preparation first, Colab later (G1 still has to run by 21 Nov
  to enter the draft). Wording adopted for the draft: external sets are named by their B1 tier in
  their own dataset (OCTID CSC and MH: D; OCTDL MH: B, 1.9% by images, 28 of 821 patients = 3.4%),
  under "agreement with published labels", with A1 rule 7's sentence kept; "rare" here means label
  scarcity within a dataset, not prevalence. P3 goes to the supplement, both directions; the main
  text cites only the locked count (MIRAGE called 26 of 332 OCTDL normals NORMAL) and points to P3,
  with no claim about the cause; no padded P3. The draft states that Yoo's rare images came from web
  searches and were labelled with knowledge of their source pages, that the release (146 images) is
  not the paper's set (119), and that web availability gives no right to redistribute; W1 adds that
  web-trained models (DINOv2) may have seen these pictures, which cannot be checked. P9 is worded
  as a per-scan AUROC of this prototype score (for OCTDL the interval resamples patients; the
  CSV's "patient units" note refers to the interval only); the 5% cut-off is retrospective;
  MIRAGE's OCTDL value (0.357) says this score ranks OCTDL scans the wrong way, not what MIRAGE's
  features contain. The hold-out shows direction only. P10 added (rule above) for B5. Next phase,
  not v2: fine-tuning (LoRA), on data where image size does not predict the class. DINOv3: Lam
  requests gated access to ViT-B/16 now; v2 or next phase decided after 3 Dec.
- 18 Nov, night: numbers computed on rare images outside any committed rule are released, as A10
  was, in `results/fm_v1/posthoc/pre_rule/` with a README: the 15 Nov per-class and ensemble
  scripts (P0 and P7 first looks), the 16 Nov probe-versus-prototype and confusion checks (before
  rule 1), and the 18 Nov reviewer scripts (power, false-rare and K-mean estimates for the v2
  design; Kermany-only checks for P10). None is a result.
- 18 Nov, mentor: our protocol and the existing results are acceptable because they are
  transparent; on comparability with Yoo et al., "even the reviewer cannot identify clearly what
  it is because no one can compare" (nobody has their test split).
- 18 Nov, G1 ran: Lam ran `colab_fm_pad.ipynb` (pinned `90fd4fe`, G1 code `39c3d73`, both pushed)
  at 07:02 UTC, before the evening review entry above was written and earlier than the calendar's
  19–21 Nov. `fm_posthoc.py g1` scored it the same day; that scoring code (`36dad48`) was committed
  but not yet pushed. Checks: both archives match their receipts; unpadded controls and 1,032
  square images within 1.43e-6 of the locked features; repeats exact; GPU L4 → A100, MIRAGE
  environment differs only in `filelock` and `regex` patch versions. Outputs committed as generated
  (`d25e152`), then two sentences of the page corrected and the page regenerated (`79f51d8`; CSV
  hashes unchanged).
- 19 Nov, Lam's decisions on G1 (Fable's package, after Opus and Fable reviews and a Fable
  rebuttal): G1 goes to the supplement under the post hoc heading; the main text keeps the locked
  26 of 332 with no claim about its cause. Allowed: development and hold-out moved by at most 0.023
  at K = 1–8 (mean of 100 draws), a near-null test because the rare inputs are already near square;
  with black padding, external normals go almost entirely to rare classes for both models
  (MIRAGE OCTID 202 → 0 and OCTDL 26 → 1 called NORMAL); the rare images are letterboxed (section 3)
  and padding gives wide external scans that layout; external nine-way results depend on input
  geometry. Not allowed: that squashing did or did not cause the OCTDL result; robustness to aspect
  ratio; padded external rare "gains" as recognition; "rare is a not-Kermany bin"; "bars caused
  it"; any reading of K = 16; any MIRAGE-versus-Inception ranking from padded scores; anything
  about what the features contain. P9 caveat: the locked OCTID AUROCs hold "under the published
  input path; with black bars added, the same score ranks OCTID the other way"; the main-text
  false-rare rate holds for frame-filling inputs. G1b dropped; letterbox removal moves to v2. One
  optional main-text sentence pointing to G1, labelled post hoc: Lam and the mentor decide.
- 19 Nov, hold-out and comparability (Lam: "wording + records"): both locked sets stay; no new
  split and no new number. Adopted for the draft: the hold-out, comparability and limitation
  wording D(1)–D(3) of `pre_rule/2026-11-18/fable_holdout_plan.md`; Inception-v3 is "the backbone
  family of Yoo et al."; Yoo's 92.1 and 93.9 are context only; the RP/Stargardt footnote and the
  provenance paragraph (section 3). Sun et al. 2024 and Tai et al. 2025 added to section 10; the
  13 Nov positioning ("nobody … compares them with 1 to 16 labelled images", A3's table, which
  cannot be edited) is narrowed in section 1. Emailing Yoo et al. is optional, Lam's choice.
- 19 Nov, positioning: Lam chose "a pre-registered, shortcut-audited evaluation of frozen
  foundation models on a public rare-OCT benchmark", wording only, confirmed with the mentor at
  the 23 Nov review. The novelty of v2 is discussed in the research thread; Lam's choice is pending.
- 19 Nov, calendar: Lam brought delivery forward to 30 Nov (section 8 tables). P10 keeps its rule
  and runs 19–20 Nov after this push. Letterbox removal is not added to this study.
- 19 Nov, released in `results/fm_v1/posthoc/pre_rule/2026-11-18/` (no rule covered them): the
  Mendeley version mapping (`map_v1.py`, `v1_to_ours.csv`, `md_versions.json`), the geometry
  scripts and per-image layout (`geom.py`, `geom_a.py`, `geom_b.py`, `geom_c.py`,
  `rare_layout.csv`), the G1 reviews (`g1_review_opus.md`, `g1_review_fable.md`,
  `g1_verdict_opus_main.md`, `g1_rebuttal_fable.md`) and `fable_holdout_plan.md`. A figure of
  "128 of 146" letterboxed images quoted in the 18 Nov discussion could not be reproduced and is
  withdrawn; the rule-based count is 126.
- 19 Nov, after the draft review (Opus drafts, Fable rebuttals, Gemini 4 Carbon review, GPT 6.2
  Sol numbers check; drafts in Drive `fm_v1/draft/2026-11-19/`), Lam's decisions: (1) R2 added
  (rule above), computed only after this entry is pushed. (2) Placement: P4 and P8 go to the main
  text in one subsection headed as post hoc, beside and never replacing the locked size-only
  reference; P0, P1, P2 and P5 go to the supplement (P3, P6, P7, P9 and G1 were already there).
  (3) Hold-out table: the locked nine-way counts of 22 per class and arm, with five-way macro
  recall per K beside them. (4) The paper is a new file, `docs/report/fm_v1_paper/main.tex`, on the
  proposal's IEEE template; the proposal commit is tagged first. Agent defaults, open to Lam's
  objection: numbers are rounded half up from their shortest decimal form; the paper quotes the
  locked geometry summary for the letterbox layout, and the pre-rule count of 126 appears only in
  the supplement with its label; "resembles" (not "follows") for Sun et al.; "every rare training
  image" for Yoo et al.'s classifier; MIRAGE's pretraining on unlabelled CSC, MacTel, MH and
  Stargardt scans is stated in Methods and Limitations; "RETFound has no published frozen result"
  is dropped (A3 records frozen linear-probe results in the MIRAGE paper).
- 20 Nov, R2 computed after its rule (`65fe98c`) and code (`0ceeb56`) were pushed; the gate passed.
  The proposal commit is tagged `fm-proposal-s1` (`b90c43a`).
- 20 Nov, mentor's second feedback (relayed by Lam): the GAN-to-foundation-model line and the
  source-confounding and external-degradation findings have real scientific value; a paper should
  focus on the reliability and generalisability of the models, not on MIRAGE beating other
  backbones. Three things to do: (1) control for image size and framing and check whether MIRAGE
  keeps its advantage (the most critical); (2) error analysis on OCTID and OCTDL, especially normal
  scans called other diseases; (3) sensitivity of MIRAGE and RETFound to preprocessing, so the
  conclusions do not depend on the feature extraction. No more models and no more GAN work now.
- 20 Nov, Lam's plan and decisions: two phases. **Phase 1 (to 3 Dec):** image size and framing,
  how the different OCT sources shape the shortcut, and its effect on the foundation models: E1
  (size and framing control, all four arms), E2 (external error analysis), E3 (MIRAGE and RETFound
  preprocessing sensitivity), E4 (source separability across the OCT sources we have: Kermany,
  Yoo et al.'s images, OCTID, OCTDL). One paper on 3 Dec holds the locked results and these
  controls. Success rule for "MIRAGE keeps its advantage" under the main control: MIRAGE minus
  Inception-v3, development K mean, 5th percentile over the 100 paired draws above 0; the hold-out
  is read for direction only. The E1–E4 rules are written before any of their numbers. **Phase 2
  (after 3 Dec):** the original direction: few-shot adaptation methods across foundation models,
  datasets and rare-label tiers, with the Phase-1 shortcut audit as a standard check.
- 20 Nov: Phase-1 rules E1–E4 added (subsection "Phase-1 controls E1–E4" at the end of this
  section): Opus 5.5 draft, Fable 5.2 rebuttal (19 findings, 6 must-fix), revised text (drafts in
  Drive `fm_v1/draft/phase1-2026-11-20/`). Lam's choices: E1-M as written (crop, centre square,
  256 × 256); E3 input preprocessing only; E4 main measure the few-shot source test; Kermany's 1,000
  test images in E4; contact sheet marked by Lam alone, as a non-clinician; two Colab sessions; the
  fixed E1 sentences approved; agent defaults kept (E3 criterion 3 by the locked interval, alpha
  dropped and counted, full-frame fallback). Committed and pushed before any E1–E4 number. Known
  before the rules: G1 (M-pad) and R2.
- 21 Nov, P10 done. Lam's blind marks (all 55 items; SHA256 `15a9606f…`) were committed (`abb1770`)
  before the key was joined. Check: the 10 synthetic copies were all marked "same picture" and the
  10 decoys all "different". Of the 35 screened pairs: 14 "same picture", 1 "same case, other
  slice" (MacTel 09/23), 1 "unsure" (CSC 26/27, Lam's note: probably a follow-up visit), 19
  "different". The locked duplicate screen (dHash ≤ 4) had flagged none of the 14. Four of the 22
  hold-out images have a same-picture copy in development: MacTel/19, RP/17, RP/20 (a version-2
  addition, a copy of RP/03) and Stargardt/03. Sensitivity (`P10_sensitivity.csv`, code `f6fdafd`):
  development MIRAGE minus Inception-v3 K mean 0.116 → 0.113 (p05 0.069 → 0.064) without each
  query matched to a support of its episode; hold-out MIRAGE 0.722 → 0.751 and MIRAGE minus
  Inception-v3 0.197 → 0.240 without the four images; counting "unsure" changes neither beyond
  0.001. Wording: "a keypoint screen and a blind review found 14 same-picture pairs; removing them
  changes the development comparison by less than 0.005"; never "no shared patients". The E1–E4
  results are scored on the locked episodes, so the same duplicates sit inside them; E1 can be read
  beside this sensitivity, not re-run without them.
- 21 Nov, Phase-1 Colab: Step 0 passed (MIRAGE, RETFound, DINOv2 reachable; commit `0578bce`; the
  first attempt could not read the HF_TOKEN secret, fixed by granting notebook access). Session 1
  started. Before any E1 result existed, Lam committed to run Session 2 right after Session 1
  whatever Session 1 shows. E1–E4 are scored once, after Session 2; Session 1 outputs get integrity
  checks only (receipts, code hashes, controls), never scores, before then.
- 21 Nov, Session 1 done (Lam's stamp `PHASE1 STAMP | 20261121T011510Z | session=1`): NVIDIA
  A100-SXM4-40GB, commit `0578bce`; completed render, E1-M for all four arms, E1-L for MIRAGE and
  Inception-v3, E3-ref and every E3 variant for MIRAGE (M-crop, M-bicubic, M-nostretch, M-res256)
  and RETFound (R-squash, R-pad, R-stretch, R-norm05, R-bilinear, R-res128); missing none, dropped
  none. Session logs `phase1-logs-s1-20261121T011510Z.zip` (SHA256 `c5eb784e…`). No E number was
  computed. Session 2 follows, as committed.
- 21 Nov, correction (found by the agent-loop review of the paper; Lam chose a change-log note so the
  hashed Phase-1 subsection stays unchanged): the E1 row's aside "(it passes with up to five
  non-positive draws)" is wrong. With `numpy.percentile(d, 5)` (linear) on 100 draws, p05 = d₍₅₎ +
  0.95 (d₍₆₎ − d₍₅₎) on the sorted draws, so the rule always passes with at most four non-positive
  draws, always fails with six or more, and with exactly five depends on the values (five at −0.1
  and 95 at +0.001 give p05 = −0.004). The rule itself, p05 > 0, is unchanged and is what the code
  applies.
- 21 Nov, Session 2 done (stamp `PHASE1 STAMP | 20261121T030400Z | session=2`): NVIDIA
  A100-SXM4-40GB, commit `0578bce`; completed E1-C for all four arms and E1-L for RETFound and
  DINOv2 (render from Session 1), every worker on its first attempt; missing none, dropped none.
  Session logs `phase1-logs-s2-20261121T030400Z.zip` (SHA256 `311f4863…`). While the run was
  unattended, Lam's browser view of the notebook stopped updating during E1-L-RETFound (at image 500
  of 5146), with no error and no Step 10 output; the runtime itself went on and finished. Not
  knowing this, Lam ran Session 2 again on a fresh runtime: it verified the six parts on Drive
  against their receipts, ran no worker and stamped `20261121T103537Z` (logs
  `phase1-logs-s2-20261121T103537Z.zip`, SHA256 `13d7c43b…`, no worker logs). This entry first
  recorded an interruption and an E1-L-RETFound retry from the stopped view; the logs, read after
  the copy to the laptop, show neither. No E number was computed before the copy was complete and
  every receipt matched (28 archives).
- 21 Nov, E1–E4 scored once on the laptop (scoring code as of `f6fdafd`, unchanged since; at `fb4ef19`; outputs
  `results/fm_v1/posthoc/E*.csv`, `E1_comparison.md`, `E2_comparison.md`). Checks: subsection SHA256
  same at the rule commit and in the working text; 25 feature and render archives equal to their
  receipts; every E1 control and both E3-ref full controls within 1e-4 (all pass); the three E3
  square checks pass and all ten E3 variants change the features; render fallback 0, alpha below
  255 0; laptop re-render identical for all 5,146 main images (the 781 external originals are not
  on the laptop, reported). `environment_matches_lock` is false for MIRAGE, RETFound and DINOv2
  (Colab Python 3.13 environment) and true for Inception-v3; recorded, not a gate. The first E2 run
  wrote its tables, then stopped at the E2f contact sheet because the local Drive mirror lies inside
  a project checkout; rerun unchanged with the sheet outside the project
  (`D:/octfsl-phase1-e2f/pass1/`), the tables rewritten byte for byte. Verdicts follow the
  cross-analysis and Lam's approval.
- 21 Nov, Phase-1 verdicts (approved by Lam after the cross-analysis). Cross-analysis: GPT-6.2 Sol
  recomputed E1d for all four sets, E3 criteria (1)–(2) and the E3 (3) false-rare counts with its
  own scoring code: all equal to the committed values (E1-M p05 0.002518593492). Opus applied the
  rules; Gemini 4 Carbon read as a reviewer; Fable rebutted the draft (one number error and five
  over-claims corrected). No computation error was found.
  - **E1 (verdict, E1-M): pass.** "Under the size and framing control, MIRAGE keeps a positive
    development advantage over Inception-v3 (mean 0.063, locked 0.116; p05 0.003), and also when
    effective resolution is evened out (E1-L p05 = 0.023), and also when the image is only cropped
    to its content box (E1-C p05 = 0.017); it is above the pixel-only reference (mean 0.290)."
    Beside it (description; none can change the verdict): p05 = 0.0025 with five of 100 draws at
    or below 0 and the sixth at +0.003, so no spare draw; MIRAGE K mean 0.650 → 0.649, Inception-v3
    0.534 → 0.586 (+0.052, p05 0.006; its E1 input also changes decoder, feature change 0.020–0.046
    on unchanged originals, E1a); per K p05 −0.068, −0.034, +0.015, +0.016 (K = 1, 2, 4, 8; locked
    0.001, 0.015, 0.052, 0.071); matched subset (92 queries) 0.057, p05 −0.012; hold-out mean paired
    difference positive at K = 1, 2, 4, 8 and in the K mean in all four sets; thumbnail E1-M K mean
    0.360 (z = 0.290 is the paired MIRAGE − thumbnail mean); the P10 duplicates sit in these
    episodes (locked p05 0.069 → 0.064 without them), printed beside, never re-run or projected.
    Disclosures: the per-set controls for MIRAGE and RETFound use 20 images, their 5,927-image
    control is E3-ref (Session 1), so Session 2 sets rest on 20-image controls;
    `environment_matches_lock` false for the three foundation models; the E1 header "When E1-L
    disagrees" and the printed "and also" clause differ in form (code `0578bce`, before any number).
  - **E2.** Locked: OCTID normals fail in 4–24 of 206 per arm, none failed by three or more arms;
    OCTDL normals fail in 187–306 of 332 per arm, 98 by all four, 2 by none. Under E1-M, OCTDL
    common-disease calls move to rare classes for MIRAGE (228 of 276), RETFound (64 of 177) and
    Inception-v3 (72 of 255); DINOv2 moves the other way (42 of 141 rare calls to common disease);
    Inception-v3 fails 81 of 206 OCTID normals (false rare 15 → 76). 45 of 133 E2d intervals exclude
    0.5 (including calibration rows and constant intervals); associations are descriptive, quoted
    for all four arms; no cause.
  - **E3.** (1) MIRAGE: kept within this grid (p05 0.043–0.075; M-pad 0.060 beside, not counted).
    (2) RETFound: position changed or not shown for R-norm05 (R-norm05 − Inception-v3 p95 0.110,
    mean 0.044, p05 −0.013; MIRAGE − R-norm05 p05 0.018; RETFound K mean 0.578 against 0.406
    locked); the other five meet both. (3) External false-rare: not all inside; 10 of 20 counted
    cells outside the arm's locked interval, in both directions, up to 329/332 (MIRAGE M-crop,
    OCTDL) and 332/332 (RETFound R-pad, OCTDL), listed with NORMAL recall and R1. Input preprocessing
    only; pooling and token choice are not varied.
  - **E4.** Few-shot source test (main), normal-only pairs: K-mean two-way recall 0.78–0.996 across
    arms, locked and E1-M (thumbnails 0.82–0.92); the control reduced separability for Inception-v3
    (Kermany vs OCTDL, OCTID vs OCTDL) and MIRAGE (OCTID vs OCTDL), no reduction shown elsewhere.
    Probe (secondary): every normal-only AUROC ≥ 0.994, at ceiling, differences not read. No link
    to the rare-disease task or to the false-rare rate.
  - **Summary.** "MIRAGE's development advantage survives the size and framing control (mean 0.063
    against 0.116 locked; p05 0.0025, no spare draw). External false-rare counts change under the
    control and under single preprocessing changes within this grid (10 of 20 E3 cells outside the
    locked interval), so they are reported per recipe with NORMAL recall and R1, with no cause
    given."
  - Generated pages kept as written (write-once): `E3_criteria.csv` prints "position changed or not
    shown for R-norm05"; `E1_comparison.md`'s closing line omits three E1 "Not allowed" items
    (they still apply); `E1f_holdout.csv` prints p05/p95 for a direction-only set (not read).
- 21 Nov, verification after the verdicts (no rule, no new number): scoring rerun into a scratch
  folder gave all 24 E CSVs byte-identical; a second independent recompute (GPT-6.2 Sol) matched all
  217 further values (E1b, E1e, E1f, E1g, E1h, E2a–c, E4a); a visual sheet of the 146 rare E1-M
  inputs (outside the repository) and `render.csv` confirm the content box and centre square (all
  5,927 squares follow the rule); an evidence audit (Gemini 4 Neon, 74 claims) found wording and
  source-pointer errors, fixed in `3f62b9a`.
- 21 Nov, rule E1-D (Lam's decision after the E1 verdict; written before any E1-D number). Why: E1
  passed with p05 0.0025, and P10 showed that removing the same-picture pairs moved the locked p05
  by 0.005. Lam lifts the "no new analysis rule after the Phase-1 push" gate for this one check only.
  **What:** P10 step 3's sensitivity (rule `dcbb323`, code `f6fdafd`) applied unchanged to the E1-M
  features of MIRAGE and Inception-v3: the same review key and Lam's marks (`P10_review_marks.csv`,
  SHA256 `15a9606f…`); the same matched pairs (same picture or same case; then also counting
  "unsure"; synthetic copies never count); the same exclusions (development: each query that shares a
  match with a support of its episode is dropped, and a class left with no query drops out of that
  draw's macro recall; hold-out: each hold-out image matched to a development image is dropped); the
  locked development and reporting episodes; cosine prototypes on the E1-M features (render
  `f28e8cb0…`). **Statistic:** per draw, the mean over K = 1, 2, 4, 8 of MIRAGE E1-M minus
  Inception-v3 E1-M development macro recall; n, mean, SD, p05 (`numpy.percentile`, linear), p95 and
  draws above 0; hold-out mean paired difference per K and on the K mean, direction only, K = 16
  shown and not read. **Check:** the same code on the locked features must reproduce the locked
  `P10_sensitivity.csv` rows (MIRAGE minus Inception mean_k1_2_4_8: 0.112920, p05 0.064039, and the
  "also counting unsure" row) within 1e-12; otherwise E1-D is "not interpreted". **Fixed
  sentences:** if p05 > 0: "Without the same-picture pairs, MIRAGE's development lead over
  Inception-v3 under E1-M has mean x and 5th percentile y (with them: 0.063 and 0.0025)." If p05 ≤ 0:
  "Without the same-picture pairs, the 5th percentile of MIRAGE minus Inception-v3 under E1-M is y
  (with them: 0.0025), so the E1 pass depends on episodes that contain same-picture pairs; the E1
  verdict, fixed on the locked episodes, stands." **Reading:** descriptive only; it cannot change
  the E1 verdict (rule 5; "never re-specified"). **Label:** "post hoc, rule E1-D timestamped by
  commit <sha> (21 Nov 2026), written after the E1 verdict; descriptive, cannot change the E1
  verdict; outside the locked protocol; never replaces a locked result; computed <date>".
  **Output:** `results/fm_v1/posthoc/E1D_duplicate_sensitivity.csv`. **Placement:** one sentence
  beside E1 in the paper's Results and Limitations, the table in supplement S-D. No other new
  analysis is added.
- 21 Nov, E1-D done (code `5e52ac6`, run once; `E1D_duplicate_sensitivity.csv`). Check: the locked
  rows reproduce `P10_sensitivity.csv` exactly (largest difference 0.0). Fixed sentence: "Without the
  same-picture pairs, MIRAGE's development lead over Inception-v3 under E1-M has mean 0.064 and 5th
  percentile 0.0062 (with them: 0.063 and 0.0025)." (1,196 query-episode exclusions per arm; 95 of
  100 draws above 0.) Counting "unsure" too: mean 0.0652, p05 0.0090. Hold-out without the four
  copied images, E1-M: mean paired difference +0.069 (with them +0.096), direction only. The E1
  verdict is unchanged, as the rule fixes; the thin pass does not rest on the same-picture pairs.
  An independent recompute (GPT-6.2 Sol, own scoring code) matched every E1-D value and count exactly.
- 22 Nov, pre-freeze double-check (Lam asked for it before the freeze; read-only; no rule, no new
  number). Gemini 4 Neon checked every Phase-1 and E1-D rule element against its file of record and
  the paper. GPT-6.2 Sol recomputed every number in the paper, the supplement tables, the comparison
  pages and the 21 Nov report (1,041 numbers in the prose; all 81 tables regenerate identically;
  2,439 page cells) and replayed E1 and E1-D from the archived features, all exact. Claude Fable 5.2
  reviewed the argument as a hostile referee. No score or verdict was wrong. Found:
  - Record errors, corrected in the next entry.
  - Tables that omit elements their rules require (E1-D p95, hold-out per K, K = 16 and label; P7's
    three-model line; P4's episodes per class; P9's argmax point, 5% share and padded table; G1's
    size-only comparison, hold-out counts and OCTDL destinations; E3's common-disease destinations).
    Every number is already in a CSV; the tables are completed before they are frozen (step 2 below).
  - Wording, for Lam's approval in step 2: the uncertainty of the E1 p05 was not estimated; E1-D
    still has 95 of 100 draws above 0; what E1-M did to the other arms and the hold-out (DINOv2 minus
    Inception-v3 from +0.024 to −0.044; Inception-v3 at 0.586, above size-only 0.569; MIRAGE's
    hold-out from 0.722 to 0.667); the framing left after the control; Inception-v3's whole input
    chain changed, not only its decoder; one locked-against-controls summary; the false-rare
    qualifier; E4's lowest cells; patient overlap already seen once; consistency across documents.
- 22 Nov, corrections (no score or verdict changes; the hashed rule text and write-once labels stay
  as written):
  - The E1 rule's fixed limitation says "content short side 103–496 px". The render of record
    measures 103–471 px for the 146 rare images (`E1a_checks.csv`; 103–586 px over all 5,927). The
    E1 CSV labels keep the rule's text; the paper and report state the measured range beside it.
  - The R2 row of the S5 plan table says "computed 19 Nov"; R2 was computed on 20 Nov, as its CSV
    label and the 20 Nov entry record.
  - P10 and E1-D speak of "same-picture pairs"; the exclusion they apply is "same picture or same
    case": 14 same-picture pairs and one same-case pair (`P10_matched_pairs.csv`, 15 pairs). The
    E1-D entry's closing words "the thin pass does not rest on the same-picture pairs" are too
    strong: without the pairs 95 of 100 draws are still above 0, so the pass is just as thin. Read:
    removing the pairs did not remove the pass.
  - The "Phase-1 verdicts" entry quotes the sixth-smallest draw as +0.003. The value has no file of
    record, so the paper and report no longer quote it (Lam, 22 Nov); "95 of 100 draws above 0"
    stays.
- 22 Nov, E2f dropped (Lam), before any mark, under the laptop drop order, where it comes first. The
  pass-1 sheet stays unmarked outside the repository and its key was not opened. The paper and the
  report say E2f was dropped under that rule. No other output is dropped.
- 22 Nov, Phase-1 numbers frozen, step 1 (Lam; pulled forward from 27 Nov under the pull-forward
  rule). Frozen: the 99 tracked files of record in `results/fm_v1/posthoc/`, fingerprinted (SHA256,
  text with CRLF folded to LF) in `results/fm_v1/phase1_freeze.json`; the unit tests
  (`tests/test_fm_posthoc.py`) and `fm_posthoc.py freeze-check` compare them on every run. From now on a frozen file changes only through an amendment in that
  file whose reason names an entry here (the correction of a proven error). Mentor feedback changes
  wording only. Step 2, by 27 Nov: the table completions above, then the paper's tables and figures
  join the freeze as an amendment. Phase 2 work may start now; its results stay out of this paper
  except the labelled next-phase paragraph.
- 22 Nov, framing approved (Lam: "Approve framing"), after a three-model brainstorm on the paper's
  weaker review criteria. The paper's contribution is a reusable audit: three checks any small
  multi-source benchmark can run (a size-only baseline, false-rare rates per input recipe, a
  few-shot source test), and the case study shows each one changing a conclusion. The title leads
  with the finding. The model ranking becomes one cautious sentence; pre-registration is
  presented as credibility, not as the first contribution. The wording is applied in step 2's
  diff for Lam's review. Still open: whether a condensed 8-page version keeps A3's four
  main-text items, and the shortcut and leakage citations (new sources, Lam).
- 22 Nov, Phase 2 defined (Lam: "define phase 2"): section 12. Question A, same-patient leakage
  in few-shot evaluation, first; question B, patient diversity at a fixed labelling budget, on
  the same pools; Kermany patient IDs and cached features; laptop first. It replaces the one-line
  Phase-2 description of 20 Nov; adaptation moves later.
- 23 Nov, mentor's review (first of two) and step 2 started (Lam: "Start now"). The review, its
  cross-check and rebuttal are in `docs/research/MENTOR_LEARNING_LOG.md` (Feedback 3); no number
  changed and no rule was added. Done under the freeze, wording and formatting only:
  - Tables completed with the elements their rules name (E1-D p95, hold-out per K, K = 16 and
    label; P4 episodes per class; P7 three-model line; P9 argmax point, 5% share and the padded
    table; G1 size-only, hold-out counts and destinations; common-disease destinations in the E1
    and E3 nine-way tables). Every other table regenerates byte for byte.
  - Paper reframed audit-first (title, abstract, introduction, contribution order, conclusion):
    the benchmark finding leads (size-only 0.578 at K = 1, above all four models); the introduction
    says the audit framing was adopted after the locked results. Beside the unchanged E1 verdict:
    what the rule measures, the unpaired raw size-only comparison, MIRAGE's hold-out level (0.722
    locked, 0.667 E1-M), Inception-v3's whole input path. "The narrow pass does not rest on the
    same-picture pairs" replaced by "removing the pairs did not remove the pass".
  - `fm_posthoc.py`: `.py` files join the text suffixes of the freeze fingerprint (a fresh Windows
    checkout converts their line endings); the recorded fingerprints are unchanged.
  - Not decided, for Lam and the mentor (24 Nov): the benchmark-against-external table and its
    position; G1 in the main text (19 Nov decision); the Phase-2 order (section 12).
- 24 Nov, remaining Phase-1 choices (Lam: "Fable decide what left to do except for feedbacks
  waiting, leftover findings will be for Phase 2"; decided by Claude Fable 5.2, open to Lam's
  objection at the 26 Nov review). No number changed and no rule was added; wording, formatting and
  records only.
  - Kept as drafted on 23 Nov, approval markers removed: the title, the audit-led abstract, the
    introduction's framing sentences and the conclusion.
  - One table added, no new number: every K-shot task on which all four arms were scored, side by
    side on the K mean, locked and under E1-M, each row tagged registered or post hoc with its rule
    date (`tables/e1_tasks_summary.tex`, from `E1b`, `E1f` and `P8`). It answers the pre-freeze
    check's "one locked-against-controls summary" and the mentor's benchmark-against-external
    table. It sits at the head of the post hoc subsection, which S5 rule 2 allows; moving it beside
    Table I stays with Lam and the mentor. The text says "No model leads on every task" and makes
    no new ranking (E1 rule). False-rare counts stay in the E1 nine-way table, which already
    carries NORMAL recall, destinations and R1 as E0 requires.
  - Provenance and P10 joined in one results paragraph under the post hoc heading (119 against 146
    images, the RP and Stargardt counts, five development-to-hold-out pairs on four hold-out
    images).
  - The pre-freeze wording list, closed: the false-rare qualifier now reads "each model's locked
    recipe on the published, frame-filling inputs"; E4 is worded at its lowest cells (0.674 at
    K = 1; every cell above chance); what E1-M did to DINOv2 minus Inception-v3 (+0.024 to −0.044),
    to Inception-v3 against size-only (0.586 against 0.569, unpaired) and to the hold-out nine-way
    counts (20 and 13 to 18 and 16); the leave-one-out range (0.058 to 0.068) and the framing
    residual (9% to 47% of rare inputs per class with a near-black edge run) in Limitations; the
    E1-D fixed sentence verbatim in Limitations; the full E3 scope sentence; shared patients "seen
    at least once, true number unknown". The G1 sentence is unchanged.
  - Independent check of this entry's diff the same day (a Claude reviewer, read-only): about 120
    numbers in changed sentences and 797 table cells against their files, no mismatch; 88 of 88
    tables regenerate byte for byte. Seven wording and placement findings, all applied: the
    abstract, the third contribution and the conclusion now say which results are post hoc; the
    hold-out levels under E1-M are "shown, not read" (E0: direction only) and no longer argue why
    the gap narrowed; the G1 sentence was put back to its 19 Nov form (two counts had been added;
    G1 in the main text waits for Lam and the mentor); "a lead below about 0.06 would not have
    passed" is now conditional on an equal shift, with the scaling case beside it; the Zech sentence
    stays inside the abstract line that was read; Inception-v3 above size-only under E1-M carries
    "unpaired"; the E3 pointer beside the locked false-rare rates names MIRAGE and RETFound only.
  - Sources: Zech et al. 2018 added to section 10 as the one shortcut-learning source (publisher
    page read). DeGrave et al. 2021 could not be opened and is not cited. Sun 2024 and TVST 2026
    bibliography fields filled from their Crossref and Europe PMC records.
  - Left as they are: the 21 Nov weekly report, a dated record already sent (its lines on "no
    analysis rule after this push", "not re-run without them" and "about the fifth-lowest" predate
    E1-D and the 21 Nov correction; the paper is the document of record);
    `pre_rule/README.md`, a frozen file whose 19 Nov exception note already covers the 126 of 146
    count.
  - Carried to Phase 2, not run in Phase 1: the RETFound read-out re-test and the Inception-v3
    decoder re-test (kit drafted on branch `t3/draft-oct-retest-kit`, rule section 13 not
    approved, nothing run), including the model-free pixel check on the 146 rare PNG files; why
    outside normal scans are called rare; whether MIRAGE's macular-hole weakness is disease or
    size; a preprocessing grid for Inception-v3; more support draws for the E1 percentile. The paper
    words each of these as untested.
  - Still waiting, not touched: the summary table's position, G1 in the main text, the "Next
    phase" paragraph and section 12 (mentor's second review); Zenodo publication time, archive
    locations, AI-use wording, ethics, funding, acknowledgements and venue (Lam).
- 26–27 Nov, Phase-1 settled and frozen, step 2 (Lam: "The last feedback was the final one, so we
  will settle and freeze today"). The 23 Nov review was the mentor's last; there is no second
  review (learning log, Feedback 3). No number of record changed and no rule was added.
  - Lam settled the three choices that waited for that review, each the recommended option: the
    side-by-side task table stays at the head of the post hoc subsection; G1 keeps one main-text
    sentence, now with its counts (MIRAGE padded called 0 of the 206 OCTID normal scans NORMAL,
    against 202 unpadded, and 1 of the 332 OCTDL normal scans, against 26); "Next phase" states the
    one-line plan of section 12 (note of 26 Nov), its rules marked not yet approved.
  - Pre-freeze check in three lenses (read-only): Gemini 4 Neon for completeness against the
    rules, Claude Fable 5.2 as hostile reviewer, GPT-6.2 Sol for the recompute. No wrong score or
    verdict was found. The findings were places where a table or figure did not yet show what a
    rule names. Fixed, formatting and selection from files of record only:
    - Fig. 4's Kermany panel now holds the 169 patient-disjoint normals that A2 A-5 fixes for any
      comparison with external false-rare rates (it held all 250); its counts equal E2a's locked
      rows, and its caption points to R1 in the nine-way audit table (`tab:frr`).
    - Fig. 1 (the weekly method schematic) removed: the paper never included it, and its
      "nominee = best mean over K" left out the 0.02 speed tie and Inception-v3's ineligibility.
    - R2: Table I and the hold-out table give SD and 5th–95th percentiles at every K, not only on
      the mean over K. A2: the geometry table gives the near-white share as median (min–max).
      A3 clarification: S2 gives each external share with its spread over draws. FM_PROTOCOL
      ("all five output counts"): new table S2b, the prototype head's mean count per predicted
      class (each row sums to its n). R1 beside every false-rare count: the G1 table gains rows
      for OCTID CSC, OCTID MH and OCTDL MH.
    - Smaller: the size-only content-box reference (E1) is a column of the task table; the E1-M
      p05 prints as 0.0025, as in the text; the nine-way tables name their denominators; the
      RP and Stargardt names carry footnote a wherever they appear.
    - Text that goes with them: the size-only comparisons say "unpaired means" (abstract and
      results), with the reference's 5th–95th range at K = 2 (0.466–0.629); the hold-out table
      note gives the size-only rule's 17 of 22 (E1 reference row); the task table says it holds
      disease tasks with benchmark supports and names P3 and E4a as outside it; the E1 limitations
      and the 103–471 px correction sit beside the main-text E1 table.
    - Left as caption pointers to the released CSVs: P1's other nine-way bounds, P3's per-K rows.
      Not changed: the per-K percentiles of S1, the OCTID two-way table and E1b (their means
      carry SD).
  - Recompute of every table and figure changed above (GPT-6.2 Sol, read-only, 27 Nov), from the
    archive, the input lock and the post hoc files: no mismatch. It covered the 88 spread cells of
    the development and hold-out tables, 23 geometry rows, 120 transfer cells, 300 output counts,
    the G1 and P9 rows, 35 nine-way rows, Fig. 4's 36 bar segments and Fig. 3's 146 points (PNG and
    PDF identical to an independent render), and the six numbers in the new text. Two wording points,
    applied: E1-M squares the content box on its short side, so only the short side still reaches
    the model; the P3 file holds the number of draws in which every query went to one class.
  - Frozen (step 2, amendment in `results/fm_v1/phase1_freeze.json`): the 89 tracked files in
    `docs/report/fm_v1_paper/tables/` and the six in `figures/`. The figure PDFs, which the paper
    includes, are now tracked (forced past `.gitignore`); `make_figures.py` writes them without a
    creation date, so a rerun reproduces them byte for byte. As for step 1, these files now change
    only through an amendment whose reason names an entry here (the correction of a proven error).
  - Review of the Phase-1 pull request (agent-loop, Claude Opus 5.5, read-only, 27 Nov). It made
    three findings, all applied:
    - 28 frozen tables carried this checkout's absolute path in their first source comment, so a
      rerun from another checkout would have rewritten them. The comment now gives the path from
      the repository root. A second amendment the same day changes only that comment line.
    - The E1 fixed sentence in the main text is quoted word for word again (p05 0.003); the table
      and the conclusion keep 0.0025.
    - The S2 external transfer is named among the tasks outside the task table, and the P3 order
      has a source comment.
    - Side note, applied: section 12's "Note of 26 Nov" was reworded on 27 Nov. It now says that the
      review took question B off the line, rather than "changed the order, not the content".
  - After the merge (PR #25, main `6116f93`), records and metadata only, no number changed:
    - Tai et al. 2025 has its full author list from its arXiv page, which removes the PDF's
      bibliography TODO.
    - The PDF's document title now matches the printed title.
    - At Lam's request, the root README is shortened to brief results, where to start, and a
      code map that groups every code file by project and role, with no file moved. The previous
      README stays at commit `6116f93`.
  - 27 Nov, a 5-page course report (Lam: "Rework the paper: 5 pages only"), from Lam's choices:
    the FM study plus a short Phase-0 replication section; 5 pages plus references; IEEE
    two-column; a live few-shot notebook as the demo, not yet built. The structure follows the
    course rubric: CV knowledge, implementation, design and controls, analysis and limitations,
    reproducibility.
    - The report is `docs/report/fm_v1_paper/report5.tex`, beside the long paper, whose fate Lam
      decides later. It adds no number: it reuses the frozen tables and figures, and each typed
      number names its source.
    - It keeps the four locked results that A3 places in the main text, and the E1 fixed sentence,
      limitations and E1-D sentence. The E2d table and the other post hoc tables stay in the
      extended version.
    - Three bibliography entries were added from their Crossref records: Inception-v3, CycleGAN
      and masked autoencoders.
    - The AI note is one sentence in the Acknowledgment (Lam: a small note, after precedent). Its
      place follows IEEE's author policy and its wording Elsevier's declaration template.
    - An independent read-only review (Claude Opus 5.5) found every number right, including the 40
      hand-typed cells. Its wording findings were all applied:
      - where the evaluation ran;
      - what was registered and what was post hoc;
      - no causal reading of the source test;
      - "keeps" with its mean;
      - the A1 rule 7 sentence;
      - the E1-D sentence with its label.
    - 28 Nov, at Lam's request:
      - The code line names the repository (github.com/Malnoad/Few-shot-rare-diseases).
      - The pipeline figure was redrawn with the diagram-design skill: a swimlane by where each
        step ran, split into locked and post hoc, with the input lock highlighted. It uses the
        default skin on white, and the skill's self-check and geometry check pass.
      - To keep 5 pages, the recall-against-K figure was taken out. Its development values are in
        Table I and its hold-out means in the hold-out table. The hold-out values per K (for
        example size-only 0.645 against MIRAGE's 0.536 at K = 1) are in the extended version only.
      - Pre-merge review (Claude Opus 5.5, read-only) of the README, the report and the diagram:
        - fixed: the diagram and code map no longer say every post hoc rule came before its
          numbers (P0, P6 and P7 were computed first);
        - fixed: 23–32 images per rare class;
        - fixed: the binding texts are marked never edited;
        - fixed: the E1 bullet gives its 5th percentile;
        - fixed: smaller wording, a bibliography case and figure order.
  - 28 Nov, the live demo for the talk (Lam: "Now we need a demo for our presentation"), built
    from the presentation guide's plan (branch `t3/presentation-guide`, Part 6). No number of
    record changed, and no rule was added.
    - `fm_demo.py`, with `fm_demo.ipynb` generated from it. Four steps: verify and load the
      locked attempt; one locked episode (fold 0, K = 1, draw 0, the first in the locked order);
      all 100 draws; the image sizes of Fig. 2.
    - It opens the study through `fm_posthoc.Study`, as every post hoc table does, and writes only
      to a temporary folder. It reads no image, and needs no GPU or token.
    - Step 3 recomputes all 25 development means of Table I: four encoders and the size-only
      reference, at K = 1, 2, 4 and 8, and the K mean. Each one equals the locked results
      archive (largest difference 2.2e-16). It takes about 10 s on the laptop.
    - Step 2 shows one draw as an illustration, not a result. On that draw MIRAGE scores higher
      than the size rule.
    - Tested: `tests/test_fm_demo.py`, and the notebook run in a fresh Jupyter kernel with the
      venv's packages. The Colab path (Drive mount and a clone of the public repository) is
      untested.
  - 29 Nov, Lam confirmed the 5-page report as submitted ("We gonna confirm this version"). The
    confirmed PDF is `retinal312.pdf`, built on Overleaf with pdfLaTeX from the upload package of
    28 Nov (`report5.tex`, its five tables, both figures and the bibliography), SHA256
    `22067f72ddb39b3590496158f0920a69adcf5699e059d50bf220abdbae79ff01`. Its text equals the
    repository build of `report5.tex` character for character (whitespace aside), with the same
    6 pages and page breaks. The PDF is not tracked; `report5.tex` stays its source.
  - 29 Nov, the demo as a self-contained package (Lam: "Package demo into a .zip"):
    `fm_demo.py package --out <zip>`, about 200 MB. It holds the demo, the locked code it imports, the
    protocol text and the 12 locked files that `fm_posthoc.Study` checks, with a README and
    pinned requirements (numpy, scipy, pillow, matplotlib).
    - The demo now looks for `locked/` beside itself first.
    - Tested from an empty folder with a new Python 3.12 environment installed from PyPI: the
      terminal run and the notebook both match all 25 means.
    - The first package left out the protocol text, which `load_lock` hashes. The clean test caught
      it, and a unit test now checks for it.
  - 29 Nov, after the harsh-examiner review (Claude Fable 5.2, read-only; review in
    `D:/Few-shot/presentation_assets/examiner_2026-11-29.md`, outside the repository), Lam's
    decisions. No number of record changed, and no rule was added.
    - The headline uses mean-based wording. Size-only scored 0.578 at K = 1 against MIRAGE's 0.495,
      both unpaired means, and no paired test was run. The examiner's informal paired check is not
      a study number and is never quoted.
    - The 5-page report's title becomes a question: "Does Image Size Alone Beat Frozen Foundation
      Models at One Shot? A Pre-Registered Audit of a Rare Retinal OCT Benchmark". Lam asked for
      wording between the agent's recommendation ("Outscores ... on Average") and how known papers
      name such cases. Audits that test simple baselines often take a question title (Dacrema et
      al. 2019, "Are We Really Making Much Progress?"; Tian et al. 2020, "... Is All You Need?"),
      and the abstract gives the answer with its numbers. The extended paper (`main.tex`) keeps its
      title for now.
    - No paired test before 3 Dec. It is answered in Q&A as future work.
    - `report5.tex` reopened for wording only, which supersedes the version confirmed this
      morning:
      - "beat" made mean-based in the abstract, discussion and conclusion;
      - E3: "stayed ahead" now carries its means (0.096 to 0.124, from the frozen
        `E3_development.csv`);
      - the E1 fixed sentence is introduced as the rule's sentence and set in quotation marks
        ("unrounded" before 0.0025);
      - P10 names its SIFT keypoints, Lowe ratio 0.75 and RANSAC homography.
      - Table IV was left as it is: the confirmed PDF shows no collision; the examiner's
        "(raw content box)E1-M" came from extracted text.
    - Still 6 pages (5 of text). The new upload package is `report5_overleaf_v2.zip`; Lam
      re-confirms the PDF.
    - `ipykernel` is installed in `D:/Few-shot/.venv` (23 new packages, none upgraded), so the
      notebook runs in VS Code on the laptop.
  - 29 Nov, examiner round 2 (score about 8.0). Lam's choices: three additions to the report,
    three talk items for the guide thread, the demo package as a GitHub release, and the merge
    after the report changes. No number of record changed, and no rule was added. Every number
    added to `report5.tex` comes from `main.tex` or a frozen table, and names its source.
    - Table II note: a zero count has a cluster interval of 0.000–0.000, because a resampled zero
      stays zero. MIRAGE's exact upper bounds are 0.022 (0 of 169) and 0.015 (0 of 250), from
      P1, post hoc, `tables/p1_exact_bounds.tex`.
    - Timing clause: the extraction times describe our code, not the architectures. Inception-v3
      ran as an eager Keras call resizing each image twice (`fm_extract.py` l.312–316); the
      others ran in PyTorch inference mode (l.444–448). The cause of the gap was not measured.
    - Disclosures from `main.tex`:
      - the pre-lock width-and-height check, 0.659 leave-one-out;
      - E1's per-K 5th percentiles, −0.068, −0.034, +0.015 and +0.016;
      - the optimistic nominee score, in Limitations;
      - why size-only scores 0.500 on OCTID, in the Table III note;
      - one E2 result, OCTDL: 187 to 306 of 332 normal scans failed per model, 98 in all four.
    - To keep the text on 5 pages:
      - the Software sentence no longer repeats the notebook pinning;
      - the Phase 0 context clause and the E4 sentence are shorter, and E4's caveat now lives
        only in the Discussion;
      - the gap between top floats and text is 12 pt instead of about 20 pt.
      The text, Acknowledgment and start of the references end on page 5 of 6. The new upload
      package is `report5_overleaf_v3.zip`.
    - The demo package is published as the `demo-v1` GitHub release, and the README links it. It
      holds the code and locked archives with image features, file names and checksums. It has no
      image, token or e-mail address (checked 29 Nov).
    - Sent to the guide thread: a stronger F6 answer with no new number (size-only's 5th–95th
      range at K = 1, 0.481–0.663, contains MIRAGE's 0.495), three new answers, a computer-vision
      backup slide (t-SNE, CAM review, CycleGAN design, domain AUC), and Lam's own AI-use answer.
  - 30 Nov, the demo becomes "page plus terminal" (Lam's choice after the examiner's demo review,
    round 3 in `examiner_2026-11-29.md`). The examiner's prototype explorer page moves into the
    repository: `fm_demo.py explorer --out <page.html>` fills `fm_demo_explorer.template.html`.
    No number of record changed, and no rule was added.
    - The page shows any of the 2,000 locked development episodes in the width-height plane, each
      query's call by one encoder and by the size rule, and the 100 draws behind each Table I mean.
      It embeds no image and shows no paired statistic; one episode is labelled an illustration.
    - Its calls come from `arm_calls` and `size_calls` after the usual SHA256 checks. It is written
      only if step 3's gate passes and the 25 means rebuilt from its own data equal the locked
      archive; the page recomputes them again on load and shows a red line if any differs.
    - Tested in `tests/test_fm_demo.py`: the rebuild on synthetic data with different labels per
      fold; the template's one data slot and offline loading; and the page's own JavaScript, run
      in Node, which rebuilds the same cells and flags a changed call or a retyped label. On the
      locked attempt: all 25 means; the page's nearest-mean rule against the stored size call for
      every query of the 2,000 episodes; and fold 0, K = 1, draw 0 at 0.597 (MIRAGE) and 0.450
      (size), as the terminal prints.
    - After an independent review, three changes to the examiner's template:
      - the poster view used for slide 20 now carries the episode's name, "an illustration, not
        a result", "unpaired" and the check line;
      - stacked dots in the strip now shrink their spacing so every draw keeps its own centre
        (before, up to 46 of 100 could be hidden at poster size);
      - the check also compares every printed mean label with its rounding.
    - The talk shows the page first, then the terminal's step 3 as the proof.

### Phase-1 controls E1–E4 (rules fixed 20 Nov 2026, before any E number)

On 20 Nov the mentor asked for three things: M1, control image size and framing, then check whether
MIRAGE keeps its advantage (the most critical); M2, error analysis on OCTID and OCTDL, especially
normal scans called other diseases; M3, sensitivity of MIRAGE and RETFound to preprocessing, so the
conclusions do not depend on the feature extraction. Lam turned these into E1 (M1, all four arms),
E2 (M2), E3 (M3) and E4 (source separability across the OCT sources we have). No new model, no GAN
image, no download beyond the locked OCTID and OCTDL files.

**Rules shared by E1–E4.**

1. *Rules before numbers.* This subsection is committed and pushed before any E number exists. The
   scoring code checks that the commit adding it is on `origin` (`rule_commit`, as for P9) and also
   stores the SHA256 of this subsection's text at that commit; if the working text differs, every
   output label says so. After this push no analysis rule is added. A later edit may only fix a bug
   that stops a run; it is dated under "Changes" and never changes a parameter, a variant, a set or
   a reading rule.
2. *Locked results never change.* Every E output is post hoc and every row carries: "post hoc,
   Phase-1 rule E<n> timestamped by commit <sha> (<date>), computed <date>; outside the locked
   protocol; never replaces a locked result". Rules 2–4 of the S5 plan apply. Everything is
   released (A1 rule 6), including failed checks.
3. *Written knowing the results.* These rules were written after every locked result and every post
   hoc result to date (P0–P10, G1, R2). Two cells are known in advance and are labelled so: E3's
   M-pad is G1's padded MIRAGE (18 Nov), and the locked values beside every E number are R2's.
   Everything else in the design comes from pixel geometry and run times. Hence one main control,
   one success rule fixed by Lam, and secondary variants read only as descriptions.
4. *Same machinery.* The locked inventories, the locked development episodes (5 folds × K = 1, 2, 4,
   8 × 100 draws), the locked reporting episodes (K = 1, 2, 4, 8, 16 × 100 draws), the locked
   nine-way roster and the cosine prototypes (section 5, step 6). E1 and E3 draw no random numbers.
   E2 and E4 draw with `numpy.random.default_rng([42, namespace, …])`, namespaces 12101–12103 and
   14101–14103 (in use already: 5101/5102, 6101/6102, 7101/7102, 8101/8102, 9101, 9201,
   10101–10103). Cluster intervals keep the locked convention (5,000 draws, seed 0).
5. *One verdict.* Only E1's success rule gives a verdict on M1. E1's secondary variants, E3's grid
   and E4 are printed beside it with fixed sentences and cannot overturn or rescue it.
6. *Failures are reported.* A failed Colab step may be rerun once, unchanged. An arm that cannot load
   is "unavailable" for that experiment. A failed check is reported with its numbers and the label
   "not interpreted". No step stops on a property of an image: every such case has a fixed handling
   below.
7. *Images stay out of the repository.* Raw data is read-only. Rendered inputs, thumbnails, image
   copies and contact sheets live in Drive `octfsl/fm_v1/final/<attempt>/phase1/` with a SHA256
   receipt per archive. Only CSVs and generated Markdown pages enter `results/fm_v1/posthoc/`.

**Definitions (E0).**

- *Images.* Main: the locked `extraction_inventory.csv`, 5,146 images (146 rare, 4,000 Kermany
  fitting, 1,000 Kermany test). External: `external_extraction_inventory.csv`, 781 images (OCTID
  410, OCTDL 371). Each file is checked against its locked SHA256 before use. Feature files keep
  inventory order and the locked cache format, keyed by the original paths, so the locked readers
  (`fm_evaluate.open_features`, `fm_external.external_features`) read them unchanged.
- *Decoding.* PIL `Image.open`, then `.convert("RGB")`, which drops alpha as every locked recipe
  does. The render step records per file the mode, the container format (`Image.format`) and the
  smallest alpha value; files with alpha below 255 are counted and reported, not stopped. *Grey*
  means `.convert("RGB").convert("L")`, as in `fm_extract.geometry`.
- *Content box.* The A2 border rule (rows of grey range ≤ 8 peeled from the top, then the bottom;
  columns from the left, then the right) applied to the grey original, then applied again inside
  the remaining box until it removes nothing. The first pass equals `fm_core.border_share`. Both
  boxes are recorded per image. If the final box is empty or has a side under 32 px, that image
  keeps its full frame, is flagged and counted. No image is re-cropped after the run.
- *Development macro recall.* R2's unit: per (K, draw), macro recall over the 124 development queries
  with the five folds pooled. K mean: the mean over K = 1, 2, 4, 8 within a draw (A2 B-1); a draw
  that lacks any K makes the K mean "not evaluable". Spread: n, mean, SD, 5th and 95th percentile
  over the 100 draws (`fm_evaluate.draw_summary`, numpy linear percentiles). Paired difference: arm
  minus arm on the same draw. This spread is over support draws on 124 fixed queries, not a
  confidence interval (section 5).
- *Hold-out.* The legacy 22 on the locked reporting episodes: macro recall per K and the mean number
  named correctly (mean of 100 draws), and the nine-way counts. Read for direction only: the sign of
  the mean paired MIRAGE − Inception-v3 difference, per K and in the K mean. K = 16 is shown, never
  read.
- *Nine-way audit.* The locked roster; prototypes from the same feature set's 4,000 Kermany fitting
  images and 124 development rare images. False-rare rate on the 169 patient-disjoint Kermany
  normals, the 206 OCTID normals and the 332 OCTDL normals, with the locked intervals
  (`fm_evaluate.nine_way_intervals`); beside it NORMAL recall, the destinations (NORMAL; CNV, DME or
  DRUSEN; any rare) and R1.
- *Colab checks, per arm and feature set.* Control: unchanged originals through the locked
  extraction path, compared with the locked features (maximum difference ratio ≤ 1e-4, the A2 A-6
  tolerance): all 5,927 images for MIRAGE and RETFound (E3-ref below), and for DINOv2; the first 20
  inventory rows for Inception-v3. Repeat: 5 inputs encoded twice, recorded. Identity: code,
  environment and any override, recorded in `identity.json`. An arm whose control fails has its
  numbers released as "environment differs from the lock; not interpreted".

| # | Analysis | Rule (fixed before computing) | Question | Tier |
|---|---|---|---|---|
| E1 | Size and framing control, four arms | **Main control E1-M**, one render per image shared by all arms: decode (E0); crop to the content box; centre square of side s = min(w, h) inside it (offsets floor((w − s)/2), floor((h − s)/2)); resize to 256 × 256 with PIL BICUBIC (`reducing_gap=None`); save as 8-bit RGB PNG. Each arm reads that PNG exactly as its locked extraction reads a file, with its locked transform and weights (Inception-v3: `stage3_classifier.load_image`, whose 256 × 256 resize leaves the input unchanged; the others: PIL open, `.copy()`, `encode`). The Colab render is the render of record: rendered twice, pixel hashes equal, archived with a receipt; features are extracted from those files. **Secondary, descriptive:** E1-L, resolution floor (E1-M with the resize replaced by 128 × 128 BOX, then 256 × 256 BICUBIC; 7 rare images have a content side under 128 px: CSC 2, MH 4 of which one hold-out, Stargardt 1); E1-C, crop only (no square, no resize; each arm then squashes or crops as locked; the mirror of G1). **References without a model,** on the same episodes and roster: size-only (locked, A2 N-1); content-size (the same rule on the content box's width and height); thumbnail (grey of the arm input of each variant, and of the original for "raw"; 16 × 16 BOX; 256 values / 255; nearest mean support, squared Euclidean, first class on ties; for E1-C a squashed non-square crop). **Matched subset:** development queries whose content short side lies in [L, U], L the largest class minimum and U the smallest class maximum over the 124 (pre-rule geometry: 164–296 px, 92 queries); supports are not matched. **Outputs** (one CSV each; `E1_comparison.md` generated from the CSVs): E1a checks: E0 checks, render receipt, laptop re-render agreement (count and largest grey difference; a report, never a stop), Inception-v3 decoder change (20 Kermany, 10 OCTID, 10 OCTDL originals decoded by PIL and saved as PNG, features against the locked ones), and the framing residual per source and rare class (A2 share of the controlled input; share of inputs with a near-black edge run, rows or columns with ≥ 95% of pixels ≤ 8, over 5% and over 10% of the side; near-white share); E1b development per arm, feature set (locked, E1-M, E1-L, E1-C), K and K mean, references beside; E1c paired differences (each FM − Inception-v3 within a feature set; each set − the arm's locked); E1d success table; E1e matched subset; E1f hold-out; E1g nine-way with the thumbnail row; E1h smallest and largest E1-M MIRAGE − Inception-v3 K mean with each development query left out (as P1). **Success rule (Lam, 20 Nov; fixed):** d_r = mean over K = 1, 2, 4, 8 of (MIRAGE E1-M − Inception-v3 E1-M) development macro recall on draw r; n must be 100, otherwise "not evaluable"; p05 = `numpy.percentile(d, 5)`, linear (it passes with up to five non-positive draws). p05 > 0: MIRAGE keeps its development advantage under the size and framing control; otherwise it does not. If either arm fails its control: "not evaluable", never re-specified. The verdict is E1-M alone. **E1d prints beside it** the same statistic (mean, SD, p05, draws above 0) for locked, E1-M, E1-L and E1-C, and two companion lines on the same draws: MIRAGE E1-M minus the content-size reference and minus the E1-M thumbnail (mean, p05). **Fixed sentences.** Pass: "Under the size and framing control, MIRAGE keeps a positive development advantage over Inception-v3 (mean x, locked 0.116; p05 y); it is / is not above the pixel-only reference (mean z)." Fail: "MIRAGE does not keep its development advantage under this control (mean x, p05 y); halving MIRAGE's input resolution alone moved its K mean by w (E3 M-res256)." When E1-L disagrees: "…, but not / and also when effective resolution is evened out (E1-L p05 = v)"; E1-C is quoted the same way. The hold-out is read for direction only. **Limitations stated with every E1 result:** the centre square drops lateral retina unequally by source and class; MIRAGE now gets 256 px of detail enlarged to 512; E1-M does not remove effective resolution (content short side 103–496 px), field of view, scanner appearance, compression, intensity, black-clipped background against speckle, or Kermany's white fill wedges. **Not allowed:** that size or framing "explains" or "does not explain" the locked advantage (say "survives" or "does not survive this control"); "keeps" without the mean beside it; any cause for an external false-rare rate; recognition from a lower false-rare rate without R1; E1-L or E1-C as the main result; any reading of K = 16; a new ranking or nomination; "robust to framing" beyond these three variants | M1 | Always (Colab) |
| E2 | External error analysis | Laptop only, on the locked nine-way outputs and those of E1-M, E1-L and E1-C. **Sets:** OCTID NORMAL (206) and OCTDL NORMAL (332, 110 patients); the 169 patient-disjoint Kermany normals as calibration rows; external rare scans (OCTID CSC and MH, OCTDL MH) in the supplement. A *failure* is a normal scan given any class but NORMAL; a *false rare* is one given a rare class; both are reported, and the split of failures into common disease (CNV, DME, DRUSEN) and rare is shown everywhere. **E2a destinations:** counts in each of the nine classes and the three groups, per arm, source and feature set. **E2b overlap:** per source and feature set, normals failed by 0–4 arms; per pair of arms, the Jaccard index of the failure sets and of the false-rare sets ("—" when both are empty) and the share given the same class. **E2c transitions:** locked → E1-M, 3 × 3 counts per arm and source. **E2d image properties** of the original: width, height, aspect ratio, A2 border share, near-white share, grey mean, grey SD, and for OCTDL file mode and container format. Per arm, source and feature set (locked, E1-M): n, median and quartiles for failed and not-failed scans; failure share per tertile (cut points the 1/3 and 2/3 quantiles of that source's normals, numpy linear, ties to the lower tertile); the property's AUROC for failed against not-failed (P9's `auroc`) with a 95% percentile interval from 2,000 resamples of units within each group (images for OCTID, patients for OCTDL; namespace 12101). Fewer than 5 scans in either group: counts and medians only. The main-text table is fixed now: OCTDL normals, locked features, the seven common properties × four arms. The page reports how many of all E2d intervals exclude 0.5; any association quoted in the text is quoted for all four arms. No p-value, no test. **E2e OCTDL per patient:** patients with all, some or no scans failed; failure share averaged per patient (as P3); scans per patient. **E2f blinded contact sheet:** groups per source from the locked nine-way, "consensus failure" (non-NORMAL from ≥ 3 arms) and "consensus normal" (NORMAL from ≥ 3 arms); 16 per group at random (all if fewer; namespace 12102) plus 8 patient-disjoint Kermany normals as anchors; one random order (namespace 12103), neutral IDs, no label, group, output or source in any file name. Pass 1 shows only the E1-M square; Lam's marks are saved and their SHA256 recorded in `CONTEXT.md`; pass 2 shows the original scaled to 640 px wide, marks hashed the same way, then unblinding. Checklist: tilted or curved scan; low signal or heavy speckle; retina cut at an edge; visible bands or frame; overlay text or markers; visible abnormality (yes, no, unsure); scan width (narrow, wide). Result: counts of each mark per group within source; a group under 8 images is shown in full, with no comparison. One rater, not a clinician (Part E may add a second). Images stay in Drive and enter the paper only after Lam checks the dataset licences. **Allowed:** where normals go; how much the arms share failures; descriptive associations quoted for all four arms; visual descriptions by a non-clinician. **Not allowed:** causes; that a dataset's labels are wrong; clinical readings; significance | M2 | Always (laptop) |
| E3 | Preprocessing sensitivity, MIRAGE and RETFound | **Base:** the locked recipe on the original images (no E1 control); each variant changes exactly one step; Inception-v3 and DINOv2 keep their locked features. A variant is a PIL step placed before the locked transform, or the replacement of one function or constant of the locked transform inside its own worker process; the override is recorded by name and value in `identity.json`; no hashed file is edited. **MIRAGE** (locked: resize in the file's own mode to 512 × 512 bilinear → L → /255 → per-image min-max → model → LayerNorm, mean of patch tokens): M-crop (short edge to 512 bilinear, centre crop 512), M-bicubic (BICUBIC at the 512 resize), M-nostretch (no per-image min-max), M-res256 (256 × 256 bilinear, then the locked path); M-pad is G1's padded MIRAGE, reused and labelled "known before this rule (G1, 18 Nov)". **RETFound** (locked: RGB → short edge 256 bicubic → centre crop 224 → ImageNet mean and std): R-squash (256 × 256 bicubic first), R-pad (black pad to square, `fm_pad_extract.pad_to_square`), R-bilinear (short edge 256 bilinear first), R-stretch (per-image min-max of the 8-bit RGB image to 0–255 over all channels, `np.round`), R-norm05 (mean and std 0.5), R-res128 (short edge 128 bicubic first). **Checks:** E3-ref, the E3 code path with the locked values through the same override mechanism, on all 5,927 images, must match the locked features within 1e-4, otherwise that arm's E3 is "not interpreted"; M-crop, R-squash and R-pad must leave the 1,032 square main images within 1e-4 of the locked features; every variant must differ from the locked features on at least one non-square image by a ratio above 1e-3, otherwise "no effect, change not applied"; repeats as E0. **Outcomes per variant:** development per K and K mean; paired differences against locked Inception-v3 and against the arm's locked features; hold-out direction; nine-way with R1 and NORMAL recall; per arm, the range of its variants' development K-mean means. **Criteria (fixed):** (1) MIRAGE: for each of M-crop, M-bicubic, M-nostretch and M-res256, p05 of the K mean of (MIRAGE variant − Inception-v3 locked) > 0; "kept within this grid" if all four, otherwise "sensitive to <list>"; M-pad shown beside, not counted. (2) RETFound: for each of the six variants, p95 of (RETFound variant − Inception-v3 locked) < 0 and p05 of (MIRAGE locked − RETFound variant) > 0; "position unchanged within this grid" if all six meet both. (3) External false-rare: for each variant, the false-rare count on OCTID and on OCTDL lies inside the arm's locked 95% interval (`fm_evaluate.nine_way_intervals`); "stable" if all, otherwise listed with NORMAL recall and R1 beside; ranks among the four arms are listed as description only. **Scope written into every E3 result:** "input preprocessing only; pooling and token choice are not varied" (unless Part E choice 2 adds a pooling variant before the push). If RETFound is unavailable, E3 reports MIRAGE alone and says "RETFound unavailable in E3". **Not allowed:** a "better" recipe; replacing a locked number; "robust to preprocessing" or "does not depend on feature extraction" beyond this grid; anything about what the features contain or about fine-tuning | M3 | Always (Colab) |
| E4 | Source separability | Laptop only; the laptop run is the run of record (scikit-learn version recorded). **Sources and units:** Kermany, the 1,000 locked test images (pid); Yoo's 146 rare images (image; no patient IDs, the duplicate screen linked no pair); OCTID 410 (image; no patient IDs, so optimistic); OCTDL 371 (patient). **Pairs:** the six source pairs, and three normal-only pairs (Kermany test NORMAL 250, OCTID NORMAL 206, OCTDL NORMAL 332) where only the source differs; pairs with the rare images are labelled "different sources: source and disease are mixed". **Feature sets:** G (width, height, aspect ratio, A2 border share of the original); S-raw (8 grey statistics of the original: mean, SD, 1st, 50th and 99th percentile, share ≤ 8, share ≥ 250, entropy in bits of the 256-bin histogram); S-E1 (the same on the E1-M input); A-locked and A-E1 (each arm's locked and E1-M features). **Main measure, few-shot source test:** on the normal-only pairs, two-way cosine prototypes source against source with K = 1, 2, 4, 8 units per source as supports (one image per unit) and every image of the other units as queries; 100 draws (namespace 14103); two-way macro recall (chance 0.50), per arm, locked and E1-M, with the raw and E1-M thumbnails as the pixel reference; paired E1-M − locked difference per draw. **Secondary:** per-column AUROC of G and S with no fit; the logistic probe with `StratifiedGroupKFold(5, shuffle=True)` grouped by unit (random_state = `default_rng([42, 14101, pair]).integers(2**31 − 1)`), `fm_core.fit_logistic` for A sets and the same objective without row normalisation for G and S (columns z-scored on the training fold, a column with SD 0 dropped in that fold); out-of-fold scores pooled into one AUROC; 95% intervals from 2,000 resamples of units within each source over the pooled scores, without refitting (namespace 14102); paired S-E1 − S-raw, A-E1 − A-locked, A-locked − S-raw. Fits that do not converge are counted, never retuned. **Reading (fixed):** AUROC ≥ 0.95 "near-perfectly separable", 0.80–0.95 "strongly", 0.60–0.80 "partly", below 0.60 "hardly"; both AUROCs ≥ 0.99: "at ceiling; the difference is not read"; "the control reduced separability" only if the paired interval lies wholly below 0 (probe), or the p95 of the paired K-mean difference is below 0 (few-shot test). **Not allowed:** that the models use the source in the rare-disease task; that a low value means no source information; any causal link to the false-rare rate | Lam (source) | Always (laptop) |

**GPU plan and drop order.** Measured: the lock (L4) took 1.7 (MIRAGE), 2.4 (DINOv2), 3.7
(RETFound) and 34 min (Inception-v3, eager Keras, one image at a time) for all 5,927 images; G1
took 32 min for Inception-v3 on an A100. Session 1 (required, about 3 h): setup, render, E1-M for
all four arms, E1-L for MIRAGE and Inception-v3, all of E3. Session 2 (optional, about 1.5 h): E1-C
for all four arms, E1-L for RETFound and DINOv2. If GPU time runs short, drop in this order: E1-C
and E1-L for RETFound and DINOv2; E1-C for MIRAGE and Inception-v3; E3 R-res128 and R-bilinear; E3
R-stretch and R-norm05. Never dropped: the checks, E1-M for all four arms, E1-L for MIRAGE and
Inception-v3, E3-ref, M-crop, M-bicubic, M-nostretch, M-res256, R-squash and R-pad. On the laptop,
drop in this order: E2f, the E4 probe rows, the E2d intervals, E1e, E1h. Never dropped: E1a–d,
E1f–g, E2a–c, the E2d main-text table, E3's criteria, E4's few-shot source test and per-column AUROC.

**Default placement** (Lam decides; the mentor gives feedback; rule 2 of the S5 plan): E1d (the success table
with its companion lines), E1g and an E2 summary of destinations and overlap go in the main text's
post hoc subsection, beside the locked numbers. Everything else goes to the supplement.

## 9. The files we control

Keep this list short. New material goes into one of these files, not into a new one.

| File | What it is | Who changes it |
|---|---|---|
| `protocols.md` (this page) | The study in plain words, status and timeline | Kept current after every decision |
| `docs/research/FM_PROTOCOL.md` | Binding protocol v1.0 | Nobody, ever |
| `docs/research/FM_AMENDMENTS.md` | Binding amendments A1 to A3 | Lam's decisions only; frozen at the lock |
| `docs/research/FM_FIRST_RUN_GUIDE.md` | How to run the two notebooks | When a notebook step changes |
| `docs/research/CONTEXT.md` | One row per decision, with its date and reason | One new row per decision |
| `docs/research/FM_DEVIATIONS.md` | Where a locked text is wrong or cannot be followed (A2 l.63 names it) | One row per deviation, dated |
| `docs/report/fm_v1_paper/` | The paper (`main.tex`, `supplement.tex`); tables and figures are generated by its two scripts from the locked and post hoc files | Agents draft, Lam approves; rebuilt, never hand-edited numbers |
| `fm_core.py`, `fm_prepare.py`, `fm_extract.py`, `fm_evaluate.py`, `fm_external.py` | The rules as code; hashed into the lock | Only before the lock, with tests |
| `fm_notebook.py` | Builds `colab_fm.ipynb` and `colab_fm_evaluate.ipynb`; never edit the notebooks by hand | When a notebook step changes |

**Colab notebooks: what has run and what is left.** Code reaches Colab only through GitHub; each
notebook checks out the commit it is pinned to. Steps for a runner: `FM_FIRST_RUN_GUIDE.md`.

| Notebook | What it does | Needs | Status (18 Nov) | Next action |
|---|---|---|---|---|
| `colab_setup.ipynb` | October reproduction of Yoo et al. (stages 0–4) and experiments C0–C5 | GPU for stage 2; Drive | Finished: stage 4 is the run of record (`results/stage4/`); C2/C3 closed 6 Nov; C1 left open | None for the FM study |
| `colab_fm.ipynb` | Loads the four models, times them, locks the inputs, stages OCTID and OCTDL, saves all features | GPU, Hugging Face token, about 1–1.5 h | Done: attempt `final-20261113T170804Z` (13 Nov); input lock `23983827…`, external lock `3414889b…` | None; a rerun would make a new attempt |
| `colab_fm_evaluate.ipynb` | Development, nomination, legacy, nine-way and external reports from the saved features | No GPU, no token | Done: `results-20261114T093033Z.zip` (14 Nov); nominee MIRAGE | None |
| `colab_fm_pad.ipynb` | G1: MIRAGE and Inception-v3 re-extracted with every image padded to a square | GPU, no token, about 1 h (estimate) | Done 18 Nov 07:02 UTC (A100), pinned at `90fd4fe`; archives in Drive `g1/`, receipts match | None |
| `colab_fm_control.ipynb` | Phase-1 E1 and E3: renders the controlled inputs, re-extracts the four arms (E1) and the MIRAGE/RETFound variants (E3), saves archives with receipts to Drive `phase1/` | Step 0: CPU, token; Session 1: GPU, about 3 h (required); Session 2: GPU, about 1.5 h (optional) | Ready 21 Nov: built from `0578bce` (Opus and GPT 6.2 Sol, reviewed by Fable 5.2), pinned there; laptop dry run reproduces R2 | Lam runs Step 0, then Sessions 1 and 2; scoring (`fm_posthoc.py e1`–`e4`) once, after the last session |

Laptop only, no Colab: P0–P9 and G1 scoring (done), P10 (19–20 Nov, after its rule is pushed).

**Reference, opened only when needed:** `docs/research/FM_RUNBOOK.md` (every command and guard in
detail).

**Closed records.** These explain how a decision was reached. They are kept as evidence and are
no longer updated; nothing in them overrides the files above: `FM_RULE_TRACKER.md`,
`FM_TERMS_EVIDENCE.md`, `FM_EXTERNAL_MAPPING.md`, `FM_LABEL_RULE_PROPOSAL.md`,
`fm_independent_review/`, `FM_RISK_ACKNOWLEDGEMENT.md`, `FM_CODE_PLAN.md`,
`FM_CODE_REVIEW.md`, `FM_FINAL_REBUTTAL.md`, `FM_FEWSHOT_PLAN.md`, `FM_3WEEK_SPRINT.md` and the
literature digest `LITERATURE_KB.md` (all in `docs/research/`).

**Where things live outside the repository:** code on GitHub (branch `t3/fm-code-prep`, PR #24);
lock, features and results in Drive `octfsl/fm_v1/final/<attempt>/`; the lock's hashes on OSF or
Zenodo; the proposal paper in `docs/report/fm_ieee/main.pdf`.

## 10. The sources we track

The study rests on these thirteen sources (two added 19 Nov, the last on 24 Nov). A claim in the paper cites
one of them or our own files; any other paper needs a reason before it is added here.

| Source | What we use it for |
|---|---|
| Yoo, Choi, Kim 2021, MBEC 59:401 (PMC7829497) | The rare-disease images (and test counts 5/5/4/4/4), the previous study and its Inception-v3 model |
| Kermany et al. 2018, Cell 172:1122 | The four common classes and their official split |
| Zhou et al. 2023, Nature (RETFound; PMC10550819) | A model we compare; it was pretrained partly on Kermany images, which we disclose |
| Morano et al. 2025, npj Digital Medicine (MIRAGE; PMC12462498) | A model we compare; its comparison set, balanced accuracy and input scaling are our precedent |
| Oquab et al. 2024, TMLR (DINOv2) | A model we compare |
| Wang et al. 2019, arXiv:1911.04623 (SimpleShot) | Precedent for nearest-prototype classification at several K |
| Gholami et al. 2018, arXiv:1812.07056 (OCTID; Borealis DOIs in A1's evidence) | External images |
| Kulyabin et al. 2024, Scientific Data (OCTDL; PMC11009408, Zenodo 10839556) | External images, with patient IDs |
| TVST 2026 external validation on OCTID (doi:10.1167/tvst.15.1.6, PMC12786394) | Precedent for scoring against OCTID's published labels |
| Chen et al. 2026, npj Digital Medicine (EyeDiff; doi:10.1038/s41746-026-02560-2) | Same precedent: OCTID's CSR class treated as CSC |
| Sun, Wei, Wang, Zheng 2024, Medical Image Analysis 93:103102 | Prior K-shot work on Yoo's rare images (five-way, K = 1, 3, 5, trained network, three tasks); narrows our novelty claim; not a numeric comparator (other pool and training) |
| Tai et al. 2025, arXiv:2505.20149 | Reuses Yoo's data and compares with Yoo's 93.9 without defining its test set: the loose comparison we avoid |
| Zech et al. 2018, PLOS Medicine 15(11):e1002683 (doi:10.1371/journal.pmed.1002683) | The one shortcut-learning source: in chest radiography, convolutional networks identified the hospital system a film came from, which may confound predictions (abstract line read on the publisher page). Reason for adding: the paper is framed as a shortcut audit and its introduction needs one cited example |

## 11. Open items for the write-up

None of these affects the run. They are settled when the final paper is written.

- Replace the proposal's sentence that rare transfer needs "clinical confirmation" with A1's
  required wording.
- Fill the CLAIM 2024 reporting checklist if the venue asks for one.
- Add the AI-use disclosure the venue requires.
- Archive the exact locked code publicly (for example on Zenodo) for the code-availability
  statement, especially if the repository is private by then.
- Choose the venue once real results exist (deferred by Lam on 13 November).

## 12. Phase 2: patients in few-shot OCT evaluation (defined 22 Nov 2026)

Status: plan, defined at Lam's request on 22 November from a three-model brainstorm (Neon, Sol,
Fable). It is not yet a rule. As in Phase 1, the rules (pools, K, draws, decision thresholds) are
written, rebutted and pushed before any Phase-2 number. Phase-2 results stay out of the Phase-1
paper except its labelled next-phase paragraph. The mentor's view (23 Nov review) can still change
this plan.

Note of 26 Nov: the 23 Nov review and its rebuttal changed the order and took question B off the
line; the questions' text below is unchanged. Phase 2 is
one line: the Phase-1 controls become a fixed audit; a planted cue with known truth calibrates it;
same-patient leakage (question A) is a second known-truth cue; then a second source. Patient
diversity (question B) is off the line (`docs/research/MENTOR_LEARNING_LOG.md`, Feedback 3,
"Rebuttal outcome"). The Phase-1 paper's next-phase paragraph states this line (Lam, 26 Nov). The
text below keeps the order of 22 Nov until it is rewritten on branch `t3/phase2-prep`.

**Why.** Expert verification of medical images is costly, so few-shot learning and augmentation
stand in for it, and they bring new problems. This project kept meeting one of them: patients.
- Kermany's official test set has 633 patients, and 566 of them are also in its training set
  (`docs/research/CONTEXT.md`, data table).
- The web-collected rare images have no patient IDs, and the locked duplicate screen missed all
  14 same-picture pairs (P10). The Phase-1 paper calls patient overlap across splits untested.
- In October, augmenting a few patients' images (GAN) did not beat basic augmentation.

Patient IDs turn these into measurements.

**Question A (first): same-patient leakage.** How much do frozen-encoder few-shot scores rise
when the K labelled examples include other scans of the test image's patient, and does the model
ranking change?

**Question B (second, on the same pools): patient diversity.** With a fixed budget of K labelled
scans, does taking them from more patients raise recall on new patients?

**Data.**
- Kermany OCT2017, with patient IDs (`data/manifest.csv`, column pid): 84,484 images from 4,657
  patients (CNV 797, DME 768, DRUSEN 716, NORMAL 3,437 patients), a median of 5 to 12 scans per
  patient, and 896 patients filed under more than one class.
- Planning count (exploratory, not a result): the cached features hold 5,000 Kermany scans (4,000
  fitting, 1,000 test). Patients with at least two cached scans: CNV 223, DME 200, DRUSEN 209,
  NORMAL 214.
- OCTDL (patient IDs) as a second source, if its disease classes can be extracted under the
  locked recipes. The rule decides.

**Kept from Phase 1.** The four frozen encoders and their locked recipes; cosine prototypes;
K = 1, 2, 4, 8; paired draws; rules before numbers; write-once, labelled outputs.

**Design A (outline; the rule fixes the numbers).**
- Example pools of at most 30 images per class (the few-shot tier), built from patient IDs.
- Two arms on the same draws. In one, the examples are patient-disjoint from each query. In the
  other, one or more examples come from the query patient's other scans of the same class (the
  dose). Everything else is equal.
- Estimand: per K, encoder and dose, the paired difference in recall (with the leak minus
  without), averaged over query patients, with a patient-level bootstrap interval. Ranking shift:
  MIRAGE's inflation minus Inception-v3's.
- Positive control: a planted leak (the query image itself among the examples) must show
  inflation, or the run is not read.
- Gate: if the 5th percentile of the inflation is at or below 0 both at K = 1 and at the highest
  dose, A is reported as null and B becomes the main question.

**Design B (outline).** The same pools, with patient-disjoint queries. At a fixed K (4 and 8),
the budget is split as P patients times M scans each (for example 4 × 1 against 1 × 4), paired on
a shared anchor scan. Estimand: the paired difference in balanced recall on new patients, with a
patient-level bootstrap interval.

**Standard check: the Phase-1 audit on every Phase-2 result.**
- The size-only reference in the same episodes.
- The input recipe stated.
- Where an external set is used, false-rare calls with NORMAL recall and R1 beside them.

**Unit and statistics.**
- The patient is the unit: splits, resampling and counts are by patient.
- Spread over draws is reported separately from patient-level uncertainty.
- The rule fixes the number of draws. Planning figure from Sol: about 144 draws give a Monte
  Carlo error of 0.003 on a fixed-cohort mean at SD 0.036.

**Order.**
0. Before any number:
   - a literature check (is leakage already measured for few-shot frozen encoders?);
   - a check whether Kermany IDs separate eyes and visits;
   - the rule written, rebutted (Opus, Fable, Sol, Neon) and pushed.
1. A pilot of A on the cached features (laptop), with the positive control.
2. A in full (one Colab extraction session at most, with the same encoders and recipes).
3. B on the same pools.

**Not in Phase 2 for now.**
- Other modalities (blood cells, pathology): a later replication. The protocol needs only patient
  IDs and frozen features.
- Adaptation (LoRA or the last blocks): moved later, which replaces the one-line Phase-2
  description of 20 Nov. Lam confirms this with the mentor.
- New encoders and GAN.
