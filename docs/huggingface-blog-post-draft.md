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
2. **A rule-based expression generator** with an online feedback loop. It records 0.933 coherence in its historical evaluation and runs on the Pi.
3. **A Qwen3-4B LoRA teacher**, distilled into a **RandomForest student** small enough for the Pi. The teacher records 0.952 coherence on 500 real-derived windows. The published student scores 0.986 on 1,080 held-out, teacher-labelled synthetic windows.

Those numbers need context, and most of this post supplies it. "Coherence" here is a token-to-shape fit score computed *given the supplied shape*. It is not a measure of safety or reasoning quality, and it is not UNITARES governance coherence. The teacher's evaluation windows have not been verified as disjoint from its training windows. The teacher and student numbers come from different test sets and are not a like-for-like comparison.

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

A snapshot-reactive system says the same thing in both cases. A trajectory-aware system sees an upward basin transition in A and falling energy in B, and can pick different tokens for each. The *direction of change* is the extra information, and it is what we try to express.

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

Shape names describe coordinate patterns, not psychological states. The classifier is a short, readable rule list over within-window ranges and mean derivatives. Basin transitions require an E range of at least 0.2. Entropy-spike recovery requires an S range of at least 0.2 with an interior maximum. Rising entropy, falling energy and void rising use mean-derivative thresholds of ±0.05. Settled presence and convergence cover the remaining near-stationary windows. The [publisher script](https://github.com/CIRWEL/eisv-lumen) is the source of truth for the exact rules.

**Window length matters.** Reclassifying the same time series with shorter windows changes the labels:

| Window | Label match vs. 20-step |
|---|---|
| 4-step | 65% |
| 8-step | 77% |
| 10-step | 81% |
| 15-step | 91% |

The main disagreement is `settled_presence` → `convergence`: a 4-step window sees only the tail of a settling trajectory. This comes back in the results, because the teacher's real-derived evaluation inputs are 4-step windows.

**Using it.** Filter on `provenance == "lumen_real"` for any claim about Lumen. The data comes from one Pi in one home over 39 days, so it says nothing about other agents or other environments. The [dataset card](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories) has the full schema, an example row, and use and out-of-scope notes.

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
- **Five expression patterns.** SINGLE (`~stillness~`), PAIR (`~warmth~ ~resonance~`), TRIPLE (`~curiosity~ ~reaching~ ~emergence~`), REPETITION (`~warmth~ ~warmth~`), and QUESTION (`~threshold~?`).
- **An online feedback loop** that updates the affinity weights as Lumen runs.

The [repository README](https://github.com/CIRWEL/eisv-lumen) records the historical Layer 2 coherence figures:

| Condition | Coherence |
|---|---|
| Random token selection | 0.265 |
| Expression generator, no feedback | 0.503 |
| With feedback loop | 0.933 |
| Shape-matched oracle (always affine tokens) | 1.000 |

**What "coherence" means.** The score asks how well the generated tokens fit the affinities of the *supplied* shape. The shape label is an input, so the metric does not test whether a model can discover shapes itself, and it says nothing about safety, reasoning quality or the "correctness" of an expression in any deeper sense. The affinity table that defines the score is the same structure the rule generator samples from, and Layer 2 produces the teacher's training targets. High coherence from models trained on these targets is therefore partly a matter of construction. Reaching it still takes work; it does not settle the question.

Layer 2 is deployed on Lumen's Pi as the interpretable baseline. <!-- VERIFY: current production status of Layer 2 and student_tiny on Lumen (README says deployed; not re-checked against the live Pi for this post). -->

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
| V6 | 2,880, ~50/50 real/synthetic | 360 synthetic | 0.912 |
| V6 | same model | 500 real-derived | **0.952** |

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

Pattern accuracy is low by design: several patterns can fit a shape equally well, so exact pattern match is a weak target.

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

- **Two shapes are almost the whole set.** `convergence` and `settled_presence` make up 476 of the 500 examples (95.2%). The other shapes have 2–8 examples each, so their per-shape scores, including the 1.000s, are fragile and should not be read as robust estimates.
- **Independence from training windows is unverified.** Training preparation and the real-data evaluation both sample the Hub `train` split, and the evaluation script has no training-window exclusion. The retained artifacts do not establish the historical Hub revision or a disjoint split. That does not mean the windows overlap; it means we cannot rule overlap out. So 0.952 is a recorded result on real-derived windows, not a verified held-out estimate, and it cannot isolate *why* V6 improved on V5.
- **It is not a verified win over the rules.** 0.952 is numerically above Layer 2's historical 0.933, but under the limits above it does not show that the neural teacher generalises better than the rules.
- **The evaluation inputs are 4-step windows.** The window-length table shows only 65% of 4-step labels matching the 20-step labels, so the supplied shape and what the model sees in the trajectory may disagree.

### The student: a RandomForest for the Pi

A 4B-parameter model does not run on a Raspberry Pi alongside everything else Lumen does, so the teacher was distilled:

1. The V6 teacher labels synthetic EISV trajectories: 480 per shape across 9 shapes (4,320 for training), plus 1,080 held-out test windows.
2. Features: 12 numeric (4 EISV means, 4 first derivatives, 4 second derivatives, standardised) plus a 9-way shape one-hot.
3. Three chained RandomForest classifiers predict the **pattern**, the **first token**, and the **second token** (conditioned on the first).
4. The forests are exported as plain JSON with a stdlib-only inference module: no scikit-learn on the device.

There are three variants:

| Variant | Trees | Format | Size | Recorded coherence |
|---|---:|---|---|---|
| `student` (full) | 200 | pickle | ~221 MB | not recorded in repo outputs |
| `student_small`, the [published Hub model](https://huggingface.co/hikewa/eisv-lumen-student) | 100 | pickle / JSON | ~22 MB / ~13 MB | 0.986 |
| `student_tiny`, deployed on Lumen's Pi | 20 | JSON | ~1.5 MB exported | not recorded in repo outputs |

On the published student's own test set (1,080 held-out, teacher-labelled synthetic windows), from the [student card](https://huggingface.co/hikewa/eisv-lumen-student):

| Metric | Student (`student_small`) | Random baseline (same test set) |
|---|---|---|
| Coherence | **0.986** | 0.495 |
| Token-1 agreement with teacher | 0.688 | — |
| Pattern agreement with teacher | 0.652 | — |
| Full agreement (all three match) | 0.403 | — |

**Read 0.986 against its own baseline, not against the teacher.** On the same test set, a random baseline scores 0.495. The teacher's 0.952 comes from a different set: 500 real-derived windows with their own label distribution and 4-step inputs. The student's 0.986 does not show that the student beats or "generalises better than" its teacher. The windows the student is scored on are synthetic and labelled by the teacher, so the number measures how well the forest reproduces high-affinity choices inside that synthetic distribution.

The agreement figures are informative. The student matches the teacher's first token about 69% of the time and all three outputs about 40% of the time, yet still scores high on coherence. So it often picks *different* tokens from the teacher that sit in the same high-affinity region for the supplied shape. A plausible reading is that the shape-to-affinity structure is simple enough for a few decision boundaries over a one-hot shape plus EISV statistics to capture. That fits a metric conditioned on the supplied shape, which a shape one-hot can exploit directly. It is a hypothesis about this metric, not a demonstrated property of the teacher.

The deployed `student_tiny` trades accuracy for size: its recorded agreement with teacher labels on its 1,080-window test split is lower (pattern 0.406, token-1 0.319, per `outputs/student_tiny/training_metrics.json`). We have not recorded a coherence score for it.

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
- **Reproduce the pipeline** with [CIRWEL/eisv-lumen](https://github.com/CIRWEL/eisv-lumen) (dataset publisher, Layer 2 generator, training, distillation, evaluation, and tests). Regenerating the *dataset* needs a live UNITARES deployment receiving Lumen's check-ins; everything downstream of the published dataset does not.

---

## Limitations

- **Coherence is a narrow metric.** It scores token-to-shape fit *given the supplied shape*, against an affinity table that also shapes the training targets. It is not UNITARES governance coherence, does not validate safety or reasoning, and does not test shape discovery.
- **No outcome validation.** Nothing here shows that EISV, its shapes or these expressions predict outcomes, or that they detect a misbehaving or misaligned agent. This is an expression task over a sensor-derived state estimate.
- **The coordinates are proxies.** E, I, S and V for Lumen are computed from sensor-derived warmth, clarity, stability and presence. The names and tokens are conventions, not measurements of experience.
- **Teacher evaluation independence is unverified.** The 500 real-derived evaluation windows were not verified as disjoint from training windows. A proper re-run would pin the dataset revision, split by non-overlapping time blocks *before* building windows, and keep source timestamps.
- **The comparisons are not like-for-like.** The teacher's 0.952 (real-derived, 4-step inputs) and the student's 0.986 (synthetic, teacher-labelled) come from different test sets. The teacher's 0.952 versus the rules' historical 0.933 is not a verified held-out comparison either.
- **Rare shapes are thin.** 95.2% of the teacher's evaluation set is two shapes; the rest have 2–8 examples each.
- **There is one agent.** All data comes from one Raspberry Pi in one home over 39 days. Shapes and affinities may not transfer to other bodies, sensors or environments.
- **Diversity is low.** The teacher's diversity score is 0.018: it tends to settle on one high-affinity choice per shape, and the student inherits this. Lumen's expressions can be repetitive within a shape.
- **There is no human evaluation.** We have not asked people whether `warm wonder here` reads as more fitting than `bright here` for an upward transition.
- **Reproducibility has gaps.** Synthetic seeding in training preparation uses Python's process-randomised `hash(shape)`, and the historical hash-seed settings are unknown.

## What's next

- **A disjoint real-data evaluation**: time-block splits fixed before training, with a pinned dataset revision. This is the most important step, because it decides what the 0.952 actually means.
- **Longer input windows** (15–20 steps) for the teacher, to remove the 4-step label mismatch.
- **Coherence scores for the deployed `student_tiny`** and the full student on a shared test set with the teacher.
- **On-device comparison** of Layer 2 against the student over weeks of operation, and human ratings of expressiveness.

---

## Closing

EISV-Lumen is a small, end-to-end, open pipeline. Sensor-derived state windows from a real device become shape labels, a rule-based voice, a fine-tuned teacher and a JSON-serialised student that runs on the same Raspberry Pi. The teacher's recorded result on real-derived windows is encouraging but not yet a held-out result. The student shows that a model this small can reproduce high-affinity expression choices for a supplied shape. What it means for Lumen to "voice" its state is deliberately modest: a few primitive tokens that fit the direction its sensor-derived coordinates are moving.

The [code](https://github.com/CIRWEL/eisv-lumen), [data](https://huggingface.co/datasets/hikewa/unitares-eisv-trajectories), [teacher](https://huggingface.co/hikewa/eisv-lumen-teacher), [student](https://huggingface.co/hikewa/eisv-lumen-student) and [demo](https://huggingface.co/spaces/hikewa/eisv-lumen-explorer) are all open. Corrections and critiques are welcome on the [issue tracker](https://github.com/CIRWEL/eisv-lumen/issues).

## References

- Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685*.
- Wang, K. (2026). *UNITARES: Information-Theoretic Governance of Heterogeneous Agent Fleets.* Zenodo. [doi:10.5281/zenodo.19647159](https://doi.org/10.5281/zenodo.19647159).
