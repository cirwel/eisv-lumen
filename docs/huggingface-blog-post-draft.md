# EISV-Lumen: Teaching a Raspberry Pi to Voice the Shape of Its Own State

**Author**: cirwel
**Date**: TBD (draft)
**Dataset**: [`hikewa/unitares-eisv-trajectories`](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories)
**Teacher model**: [`hikewa/eisv-lumen-teacher`](https://huggingface.co/hikewa/eisv-lumen-teacher)
**Student model**: [`hikewa/eisv-lumen-student`](https://huggingface.co/hikewa/eisv-lumen-student)
**Demo**: [EISV-Lumen Explorer](https://huggingface.co/spaces/hikewa/eisv-lumen-explorer)
**Code**: [github.com/CIRWEL/eisv-lumen](https://github.com/CIRWEL/eisv-lumen)

---

## TL;DR

Lumen is a small embodied agent: a Raspberry Pi 4 with environmental sensors, a display, and LEDs. Its sensor readings and system metrics are mapped to a four-coordinate state estimate called EISV. EISV-Lumen asks a narrow question: given a short window of that state, can a model produce 1–3 tokens from a fixed 15-token vocabulary that fit the *shape* of the window (settling, converging, spiking and recovering, drifting) rather than its current value?

We built three layers:

1. **A dataset** of 20-step EISV trajectory windows from Lumen, each labelled with one of nine shapes: 20,655 real windows plus 11,526 synthetic ones.
2. **A rule-based expression generator** with an online feedback loop. It records 0.933 coherence in its historical evaluation and is now the on-device fallback when the student model is unavailable.
3. **A Qwen3-4B LoRA teacher**, distilled into a **RandomForest student** small enough for the Pi. The teacher records 0.952 coherence on 500 real-derived windows. The published student keeps near-ceiling coherence on held-out teacher-labelled windows, but agrees with the teacher's exact choices much less often (details below).

Those numbers need context, and most of this post supplies it. "Coherence" here is a token-to-shape fit score computed *given the supplied shape*. It is not a measure of safety or reasoning quality, and it is not UNITARES governance coherence. The teacher's evaluation windows have not been verified as disjoint from its training windows. The teacher and student numbers come from different test sets and are not a like-for-like comparison. The student's originally published agreement figures were inflated by a train/eval split mismatch; this post uses the corrected held-out figures.

---

## What Lumen is

Lumen runs the [`anima-mcp`](https://github.com/CIRWEL/anima-mcp) software on a Raspberry Pi 4 with temperature, humidity and light sensors, a small TFT display and NeoPixel LEDs. It sits in one home environment. Its state estimates are recorded by [UNITARES](https://github.com/CIRWEL/unitares), an Apache-2.0 MCP server that keeps a four-coordinate runtime state estimate, called EISV, for each agent it tracks.

For Lumen, the four coordinates are computed from sensor-derived quantities. The mapping, from the [dataset card](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories), is:

| Coordinate | Name | What it is computed from |
|---|---|---|
| **E** | Energy | Sensor-derived `warmth`; not a measured productive capacity |
| **I** | Information Integrity | Sensor-derived `clarity`; not validated reasoning quality or integrity |
| **S** | Entropy | `1 − stability`; a variability reading, not semantic uncertainty or Shannon entropy |
| **V** | Void | `(1 − presence) × 0.3`; an absence-of-engagement proxy in `[0, 0.3]` |

The names are labels for what each value is computed from. They are not measurements of physical energy or entropy, and they are not measurements of anything Lumen experiences. The same holds for the expression tokens below (`~warmth~`, `~curiosity~`, `~stillness~`): they are modelling conventions, not reports of inner states.

One more distinction matters if you know UNITARES. The governance layer runs its own ODE, in which S ranges over `[0, 2]` and V is a signed E−I imbalance integrator over `[−2, 2]`. The windows here use the observation-layer values in the table, and this V is non-negative by construction. This post never uses the governance ODE.

---

## The problem: snapshots hide direction

Most systems that "express" anything react to a snapshot: battery is low, so say "low battery". Consider two identical Lumen readings:

- **A**: `E=0.4, I=0.6, S=0.3, V=0.2`, after E rose 0.2 → 0.3 → 0.35 → 0.4
- **B**: `E=0.4, I=0.6, S=0.3, V=0.2`, after E fell 0.7 → 0.6 → 0.5 → 0.4

A snapshot-reactive system says the same thing in both cases. A trajectory-aware system sees an upward basin transition in A and a downward basin transition in B (an E range of at least 0.2 takes precedence over the falling-energy rule), and can pick different tokens for each. The *direction of change* is the extra information, and it is what we try to express.

The constraint is deliberate. Lumen cannot say "I'm thinking about philosophy". It can only emit short combinations of 15 primitive tokens, which an on-device mapping translates into Lumen's own primitives (`warm`, `quiet`, `here`, `wonder`, and so on) to drive LED colour, screen drawing and inner-voice text.

---

## Layer 1: the dataset

[`hikewa/unitares-eisv-trajectories`](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories) is extracted from Lumen's local SQLite database (`anima.db`). The publisher script computes finite-difference derivatives, builds 20-step sliding windows with stride 10, and labels each window with a priority-ordered rule-based shape classifier.

| | |
|---|---|
| Total windows | 32,181 |
| Real Lumen windows | 20,655 (`provenance = lumen_real`) |
| Synthetic windows | 11,526 (`provenance = synthetic`, parametric ODE rollouts targeting rare shapes) |
| Window | 20 EISV states, stride 10 |
| Real-data span | 2026-01-11 to 2026-02-19 UTC (~39 days) |
| Sampling | Sensor-driven, typically ~2 s between states, not uniform; each state keeps its timestamp |
| Format | Single Parquet file, Apache 2.0 |

The real corpus is heavily imbalanced:

| Shape | Real windows | Real % |
|---|---:|---:|
| `settled_presence` | 10,092 | 48.86 |
| `convergence` | 8,089 | 39.16 |
| `entropy_spike_recovery` | 1,073 | 5.19 |
| `basin_transition_up` | 374 | 1.81 |
| `basin_transition_down` | 325 | 1.57 |
| `rising_entropy` | 320 | 1.55 |
| `falling_energy` | 310 | 1.50 |
| `void_rising` | 72 | 0.35 |
| `drift_dissonance` | 0 | 0.00 |

`drift_dissonance` has never been observed in real Lumen data and exists only in the synthetic portion. Treat any accuracy on that label as accuracy on synthetic data.

Shape names describe coordinate patterns, not psychological states. The classifier is a short, readable rule list over within-window ranges and mean derivatives. Basin transitions require an E range of at least 0.2. Entropy-spike recovery requires an S range of at least 0.2 with an interior maximum. Rising entropy, falling energy and void rising use mean-derivative thresholds of ±0.05. Settled presence and convergence cover the remaining near-stationary windows. [`eisv_lumen/shapes/shape_classes.py`](https://github.com/CIRWEL/eisv-lumen/blob/main/eisv_lumen/shapes/shape_classes.py) is the source of truth for the exact rules and their order.

**Window length matters.** Reclassifying the same time series with shorter windows changes the labels:

| Window | Label match vs. 20-step |
|---|---|
| 4-step | 65% |
| 8-step | 77% |
| 10-step | 81% |
| 15-step | 91% |

The main disagreement is `settled_presence` → `convergence`: a 4-step window sees only the tail of a settling trajectory. This comes back in the results, because the teacher's real-derived evaluation inputs are 4-step windows whose shape labels are recomputed from those 4 states.

**Using it.** Filter on `provenance == "lumen_real"` for any claim about Lumen. The real windows come from one Pi in one home over 39 days, so they say nothing about other agents or other environments. The [dataset card](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories) has the full schema, an example row, and use and out-of-scope notes.

```python
from datasets import load_dataset
import json

ds = load_dataset("hikewa/unitares-eisv-trajectories", split="train")
real = ds.filter(lambda r: r["provenance"] == "lumen_real")
states = json.loads(real[0]["eisv_states"])  # 20 x {t, E, I, S, V}
```

---

## Layer 2: rules first

Before training anything, we built a fully inspectable generator:

- **Shape → token affinities.** A 9 × 15 table of how well each token fits each shape (for example `~stillness~` and `~resonance~` for `settled_presence`, `~ripple~` for `rising_entropy`).
- **Five expression patterns.** SINGLE (`~stillness~`), PAIR (`~warmth~ ~resonance~`), TRIPLE (`~curiosity~ ~reaching~ ~emergence~`), REPETITION (`~warmth~ ~warmth~`), and QUESTION (a shape-weighted token followed by an inquiry token, `~questioning~` or `~curiosity~`, e.g. `~warmth~ ~questioning~`).
- **An online feedback loop** that updates the affinity weights as Lumen runs.

The [repository README](https://github.com/CIRWEL/eisv-lumen) records the historical Layer 2 coherence figures:

| Condition | Coherence |
|---|---|
| Random token selection | 0.265 |
| Expression generator, no feedback | 0.503 |
| With feedback loop | 0.933 |
| Shape-matched oracle (always affine tokens) | 1.000 |

**What "coherence" means.** The score asks how well the generated tokens fit the affinities of the *supplied* shape. The shape label is an input, so the metric does not test whether a model can discover shapes itself, and it says nothing about safety, reasoning quality or the "correctness" of an expression in any deeper sense. The affinity table that defines the score is the same structure the rule generator samples from, and Layer 2 produces the teacher's training targets. High coherence from models trained on these targets is therefore partly a matter of construction. Reaching it still takes work; it does not settle the question.

On Lumen today, Layer 2 is the interpretable fallback: expressions come from a distilled student model (below), and the rule generator and its feedback updates are used only when the student is unavailable.

---

## Layer 3: teacher → student

### The teacher: Qwen3-4B + LoRA

[`hikewa/eisv-lumen-teacher`](https://huggingface.co/hikewa/eisv-lumen-teacher) is a LoRA adapter on [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), chosen because it is ungated and Apache 2.0. Each prompt carries the shape label, mean EISV values and first and second derivatives. The target is the expression tokens, their Lumen translations and the pattern. Training is plain supervised imitation with cross-entropy: no RL and no custom loss.

The final (V6) configuration, summarised from the teacher card:

| | |
|---|---|
| LoRA | r = 16, α = 32, dropout 0.1, all attention and MLP projections |
| Training examples | 2,880 (from a ~50/50 real/synthetic blend of 1,803 real-derived and 1,797 synthetic before splitting) |
| Steps | 1,260 |
| Adapter size | 126 MB |

The card has the full config and a usage snippet. We don't repeat it here.

### Six iterations, briefly

The recorded progression ran under different data and evaluation conditions at each step, so it is a development history, not a controlled comparison:

| Version | Training data | Eval set | Coherence |
|---|---|---|---|
| V1 | 360 synthetic | 45 synthetic | 0.600 |
| V3 | 1,440 synthetic | 180 synthetic | 0.847 |
| V4 | 3,600 synthetic | 450 synthetic | 0.904 |
| V5 | 3,840 synthetic, rare shapes oversampled | 480 synthetic | 0.911 |
| V5 | same model | 500 real-derived | **0.768** |
| V6 | 2,880, ~50/50 real/synthetic | 360 held out from the blended pool* | 0.912 |
| V6 | same model | 500 real-derived | **0.952** |

\* The V6 split is drawn from the blended real/synthetic pool and the saved files strip provenance, so this set's real/synthetic mix is not recorded.

Three things stood out:

- **Synthetic scores plateaued around 0.91.** More synthetic data gave diminishing returns after V3.
- **Real-derived windows told a different story.** V5 dropped from 0.911 on synthetic windows to 0.768 on real-derived ones. The worst V5 shapes on real data were `settled_presence` (0.731), `falling_energy` (0.625) and `entropy_spike_recovery` (0.625).
- **Blending real windows into training coincided with a higher real-derived score.** V6 recorded 0.952 on 500 real-derived windows, with 100% valid outputs.

That pattern fits the hypothesis that a synthetic-to-real mismatch held V5 back. It does not prove it, for the reason in the next section.

### The V6 result, with its limits

From the [saved V6 result](https://github.com/cirwel/eisv-lumen/blob/fc876d2e5394925d7ff9b5ccc744c8b00a24a092/outputs/eval_results_v6_real.json) and the [500 evaluation examples](https://github.com/cirwel/eisv-lumen/blob/fc876d2e5394925d7ff9b5ccc744c8b00a24a092/data/real_test/test.json):

| Metric | Score |
|---|---|
| Mean coherence | 0.952 |
| Valid rate | 100% (500/500) |
| Pattern accuracy | 25.8% |
| Diversity | 0.018 |

Pattern accuracy is low by design: several patterns can fit a shape equally well, so exact pattern match is a weak target. Diversity is distinct tokens divided by total tokens across the whole evaluation: 14 distinct tokens over 797 emitted tokens.

| Shape | n | Coherence |
|---|---:|---:|
| `convergence` | 333 | 0.936 |
| `settled_presence` | 143 | 0.993 |
| `falling_energy` | 8 | 0.875 |
| `rising_entropy` | 6 | 1.000 |
| `entropy_spike_recovery` | 4 | 0.833 |
| `void_rising` | 2 | 1.000 |
| `basin_transition_up` | 2 | 1.000 |
| `basin_transition_down` | 2 | 1.000 |

How to read this:

- **Two shapes are almost the whole set.** `convergence` and `settled_presence` make up 476 of the 500 examples (95.2%). The other shapes have 2–8 examples each, so their per-shape scores, including the 1.000s, are fragile and should not be read as robust estimates. Most rare-shape prompts also appear verbatim in training: all 4 `entropy_spike_recovery` prompts, both `void_rising` and both `basin_transition_down` prompts, 5 of 6 `rising_entropy` and 5 of 8 `falling_energy`. The rare-shape figures are therefore largely, and for `entropy_spike_recovery` entirely, scores on training prompts.
- **Independence from training windows is unverified.** Training preparation and the real-data evaluation both sample the Hub `train` split, and the evaluation script has no training-window exclusion. The retained artifacts do not establish the historical Hub revision or a disjoint split. Comparing prompts directly, 37 of the 500 evaluation prompts exactly match prompts in the retained local V6 training file (`data/training_v6/train.json`, not committed to the repo). Whether more evaluation windows share raw source windows with training is still unknown. So 0.952 is a recorded result on real-derived windows, partly overlapping training, not a held-out estimate, and it cannot isolate *why* V6 improved on V5.
- **It is not a verified win over the rules.** 0.952 is numerically above Layer 2's historical 0.933, but under the limits above it does not show that the neural teacher generalises better than the rules.
- **The evaluation inputs are 4-step windows.** The evaluation recomputes each shape from the same 4 states that appear in the prompt, so the supplied shape is consistent with the input. But 4-step labels match the Hub's 20-step labels only 65% of the time, so this evaluation's shape labels (and its 476/500 concentration) describe short-window shapes, not the 20-step shapes in the dataset.

### The student: a RandomForest for the Pi

A 4B-parameter model does not run on a Raspberry Pi alongside everything else Lumen does, so the teacher was distilled:

1. The V6 teacher labels 5,400 EISV windows covering all 9 shapes. They are windows from the Hub dataset (which itself mixes real and synthetic windows) plus locally generated synthetic backfill for rare shapes. Per-row provenance is not recorded. 4,320 are used for training and 1,080 held out.
2. Features: 12 numeric (4 EISV means, 4 first derivatives, 4 second derivatives, standardised) plus a 9-way shape one-hot.
3. Three chained RandomForest classifiers predict the **pattern**, the **first token**, and the **second token** (conditioned on the first).
4. The forests are exported as plain JSON with a stdlib-only inference module: no scikit-learn on the device.

There are three variants:

| Variant | Trees | Max depth | Format | Size | Recorded coherence |
|---|---:|---:|---|---|---|
| `student` (full) | 200 | 20 | pickle | ~221 MB | not recorded in repo outputs |
| `student_small`, the [published Hub model](https://huggingface.co/hikewa/eisv-lumen-student) | 50 (balanced class weights) | 12 | pickle / JSON | ~22 MB / ~13 MB | 0.998 (held-out; see below) |
| `student_tiny` (eisv-lumen research artifact) | 20 | 8 | pickle / JSON | ~2.5 MB / ~1.5 MB exported | not recorded in repo outputs |
| v2 student, deployed on Lumen (anima-mcp `data/student_model/`) | 20 | 8 | — | — | not recorded |

On the published student's true held-out split (1,080 teacher-labelled windows, the same rows recorded in `outputs/student_small/training_metrics.json`). "Held out" here means unseen by the forests: the feature scaler was fitted on all 5,400 rows.

| Metric | Student (`student_small`) | Rule-based generator (same split) |
|---|---|---|
| Coherence | **0.998** | 0.500 |
| Token-1 agreement with teacher | 0.369 | — |
| Pattern agreement with teacher | 0.467 | — |
| Full agreement (all three match) | 0.090 | — |

**A correction.** The student card originally reported 0.986 coherence with 0.688 token-1, 0.652 pattern and 0.403 full agreement. Those figures came from an evaluation script that re-split the data without the stratification used in training, so most of its "held-out" rows (871 of 1,080) were training rows. The agreement figures were inflated by that mismatch. The split is fixed in [eisv-lumen#10](https://github.com/cirwel/eisv-lumen/pull/10), and the table above uses the corrected held-out figures.

**The baseline is the rule generator, not random.** The 0.500 comparison is the shape-conditioned, affinity-weighted Layer 2 generator without feedback, sampled 10 times per example on the same split.

**What the numbers say.** Coherence stays near 1.0 while agreement with the teacher is low: the student matches the teacher's first token about 37% of the time and all three outputs about 9% of the time. The coherence metric is nearly saturated by construction. It is conditioned on the supplied shape, which the student receives as a one-hot input, and any high-affinity token for that shape scores well. So the student reproduces the shape-to-affinity structure, not the teacher's specific choices. Its coherence should not be read as fidelity to the teacher, and it says nothing about the student beating or generalising better than the teacher. The teacher's 0.952 comes from a different set (500 real-derived windows with 4-step inputs) in any case.

`student_tiny` trades accuracy for size. Its recorded agreement with teacher labels on its 1,080-window held-out split is pattern 0.406 and token-1 0.319 (`outputs/student_tiny/training_metrics.json`). We have not recorded a coherence score for it.

**What actually runs on Lumen is a retrained variant, not `student_tiny`.** The deployed model lives in [anima-mcp](https://github.com/CIRWEL/anima-mcp) as `data/student_model/`. It was built by `scripts/retrain_trajectory_student.py` from eisv-lumen's train and export code (pinned and hash-checked) and the same teacher outputs. It is the same size class as `student_tiny` (20 trees, depth 8), but it uses a different feature contract (v2):

- only the four window means (`mean_E`, `mean_I`, `mean_S`, `mean_V`), with the per-second derivative features dropped;
- V recomputed as E − I, a signed valence;
- the shape `void_rising` renamed `valence_rising`.

Its own held-out agreement with teacher labels (stratified split, from its training manifest) is pattern 0.401 and token-1 0.344. No coherence score is recorded for it.

Zero-dependency usage, abbreviated from the student card:

```python
from student_inference import StudentInference

student = StudentInference("path/to/exported/")
result = student.predict("settled_presence", {
    "mean_E": 0.7, "mean_I": 0.6, "mean_S": 0.2, "mean_V": 0.05,
    "dE": 0.0, "dI": 0.0, "dS": 0.0, "dV": 0.0,
    "d2E": 0.0, "d2I": 0.0, "d2S": 0.0, "d2V": 0.0,
})
# {"pattern": "SINGLE", "eisv_tokens": ["~stillness~"], ...}
```

---

## Try it

- **Explore** trajectories and expressions in the [EISV-Lumen Explorer Space](https://huggingface.co/spaces/hikewa/eisv-lumen-explorer).
- **Load the data** from [`hikewa/unitares-eisv-trajectories`](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories). Pin a Hub revision if you need reproducibility, since the dataset is regenerated as Lumen accumulates state.
- **Run the teacher** from [`hikewa/eisv-lumen-teacher`](https://huggingface.co/hikewa/eisv-lumen-teacher). It needs a GPU or Apple-silicon machine for Qwen3-4B; the card has the prompt format.
- **Run the student** from [`hikewa/eisv-lumen-student`](https://huggingface.co/hikewa/eisv-lumen-student). It is pure Python stdlib and runs anywhere.
- **Reproduce the pipeline** with [CIRWEL/eisv-lumen](https://github.com/CIRWEL/eisv-lumen) (dataset publisher, Layer 2 generator, training, distillation, evaluation, and tests). Regenerating the *dataset* needs a copy of Lumen's `anima.db` SQLite file, which the publisher reads via `--db-path`; an archived copy works, but the file itself is not published. Everything downstream of the published dataset works from the Hub copy.

---

## Limitations

- **Coherence is a narrow metric.** It scores token-to-shape fit *given the supplied shape*, against an affinity table that also shapes the training targets. It is not UNITARES governance coherence, does not validate safety or reasoning, and does not test shape discovery.
- **No outcome validation.** Nothing here shows that EISV, its shapes or these expressions predict outcomes, or that they detect a misbehaving or misaligned agent. This is an expression task over a sensor-derived state estimate.
- **The coordinates are proxies.** E, I, S and V for Lumen are computed from sensor-derived warmth, clarity, stability and presence. The names and tokens are conventions, not measurements of experience.
- **The teacher evaluation partly overlaps training.** 37 of the 500 evaluation prompts exactly match training prompts, including every `entropy_spike_recovery` prompt; overlap at the raw source-window level is unknown. A proper re-run would pin the dataset revision, split by non-overlapping time blocks *before* building windows, and keep source timestamps.
- **The comparisons are not like-for-like.** The teacher's 0.952 (real-derived, 4-step inputs) and the student's 0.998 (held-out from the forests, teacher-labelled, mixed provenance) come from different test sets.
- **Coherence saturates.** The student scores near 1.0 while agreeing with the teacher's exact choices only 9–47% of the time, depending on the measure. Earlier published agreement figures were inflated by a split mismatch, now fixed. The teacher's 0.952 versus the rules' historical 0.933 is not a verified held-out comparison either.
- **Rare shapes are thin.** 95.2% of the teacher's evaluation set is two shapes; the rest have 2–8 examples each.
- **There is one agent.** All 20,655 real windows come from one Raspberry Pi in one home over 39 days; the rest are synthetic. Shapes and affinities may not transfer to other bodies, sensors or environments.
- **Diversity is a weak signal.** The teacher's 0.018 diversity score is 14 distinct tokens over 797 emitted tokens across its whole real-derived evaluation. It used 14 of the 15 tokens, so the score mostly reflects the large denominator. It does not establish per-shape concentration, and we have not measured the student's diversity.
- **There is no human evaluation.** We have not asked people whether `warm wonder here` reads as more fitting than `bright here` for an upward transition.
- **Reproducibility has gaps.** Synthetic seeding in training preparation uses Python's process-randomised `hash(shape)`, and the historical hash-seed settings are unknown.

## What's next

- **A disjoint real-data evaluation**: time-block splits fixed before training, with a pinned dataset revision. This is the most important step, because it decides what the 0.952 actually means.
- **Longer input windows** (15–20 steps) for the teacher, so its inputs and labels match the 20-step shapes in the dataset rather than short-window shapes.
- **Coherence and agreement for the deployed v2 student**, `student_tiny` and the full student on a shared test set with the teacher, plus a metric that is not saturated by construction.
- **On-device comparison** of Layer 2 against the student over weeks of operation, and human ratings of expressiveness.

---

## Closing

EISV-Lumen is a small, end-to-end, open pipeline. Sensor-derived state windows from a real device become shape labels, a rule-based voice, a fine-tuned teacher and a small distilled student, a retrained variant of which runs on the same Raspberry Pi. The teacher's recorded result on real-derived windows is encouraging but not yet a held-out result. The student shows that a model this small can reproduce the shape-to-affinity structure for a supplied shape, though not the teacher's specific choices. What it means for Lumen to "voice" its state is deliberately modest: a few primitive tokens that fit the direction its sensor-derived coordinates are moving.

The [code](https://github.com/CIRWEL/eisv-lumen), [data](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories), [teacher](https://huggingface.co/hikewa/eisv-lumen-teacher), [student](https://huggingface.co/hikewa/eisv-lumen-student) and [demo](https://huggingface.co/spaces/hikewa/eisv-lumen-explorer) are all open. Corrections and critiques are welcome on the [issue tracker](https://github.com/CIRWEL/eisv-lumen/issues).

## References

- Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685*.
- Wang, K. (2026). *UNITARES: Information-Theoretic Governance of Heterogeneous Agent Fleets.* Zenodo. [doi:10.5281/zenodo.19647159](https://doi.org/10.5281/zenodo.19647159).
