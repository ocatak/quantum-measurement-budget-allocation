# Measurement-Budget Allocation in Quantum Learning: Finite-Shot Generalization Bounds

[![DOI](https://img.shields.io/badge/DOI-10.1140%2Fepjqt%2Fs40507--026--00623--7-blue.svg)](https://doi.org/10.1140/epjqt/s40507-026-00623-7)
[![arXiv](https://img.shields.io/badge/arXiv-2608.24891-b31b1b.svg)](https://arxiv.org/abs/2608.24891)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](requirements.txt)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.42-purple.svg)](https://pennylane.ai)

**How should a fixed number of quantum measurements be split between training states and shots per state?** This repository contains the code, data, and figures for the paper

> **Measurement-Budget Allocation in Quantum Learning with Finite-Shot Generalization Guarantees**
> F. Ozgur Catak, University of Stavanger.
> EPJ Quantum Technology (2026). DOI: [10.1140/epjqt/s40507-026-00623-7](https://doi.org/10.1140/epjqt/s40507-026-00623-7)
> Preprint: arXiv [2608.24891](https://arxiv.org/abs/2608.24891)

On quantum hardware, the output probability of a quantum classifier is estimated from a finite number of measurement shots. With a budget of `B = nS` shots, a learning experiment must choose the number of training states `n` and the number of shots per state `S`. The repository provides:

- a distribution-free **generalization bound** for binary quantum classifiers with finite-shot estimation (Theorem 3.1), with separate terms for the sample error, the shot bias, and the shot fluctuation;
- closed-form **budget allocation rules** for three classes of losses (Theorem 3.2), in [`budget_allocation.py`](budget_allocation.py);
- reproducible **PennyLane experiments** with variational quantum circuits (VQCs) and with a learner over the full class of two-outcome quantum measurements (Experiments 0–7b).

## Key results

- The shot error of the empirical risk has two parts. The fluctuation part depends only on the total budget `B`. Only the bias part depends on how `B` is split.
- For losses that are **convex in the score** (for example the absolute loss `|p − y|`), the shot bias is zero, and the best allocation is `n = B`, `S = 1`: use as many distinct training states as possible, with one shot each. The bound then decays as `B^(−1/2)`.
- For losses with bounded curvature, `n* ∝ d^(1/3) B^(2/3)` with rate `B^(−1/3)`. For general Lipschitz losses, `n* = 4√(dB)` with rate `B^(−1/4)`.
- In all experiments the bound holds. For the absolute loss, it is between 0.20 and 0.25 at the largest tested `n` of Experiment 6. For a learner over the full measurement class on Haar-random states, the gap grows as `√(d/n)`, and the bound exceeds it by a factor of 5.2 to 7.3 for `d ≥ 16`.

## Quick start

Compute the allocation and the bound for your own budget (requires only numpy):

```bash
python budget_allocation.py --budget 10000 --dim 16 --loss absolute    # n = 10000, S = 1
python budget_allocation.py --budget 10000 --dim 16 --loss concave     # n = 5000,  S = 2
python budget_allocation.py --budget 10000 --dim 16 --L 2 --lam inf    # general Lipschitz loss
```

```python
from budget_allocation import allocate, generalization_bound
n, S, bound = allocate(B=10000, d=16, L=2.0, lam=2.0)
```

## Setting

A binary quantum classifier is a measurement operator `M` with `0 ≤ M ≤ I`. Its score on a state `ρ` is the Born probability `p_M(ρ) = Tr(Mρ)`, which is estimated from `S` binary measurement outcomes (shots). With `n` training states and `S` shots per state, the measurement budget is `B = nS`.

Let `ℓ: [0,1] × {0,1} → [0,1]` be `L`-Lipschitz in the score, and let `λ ≥ 0` be the smallest constant for which `ℓ(p, y) + (λ/2)p²` is convex in `p` (`λ = 0` for losses convex in the score). For any `M` selected independently of the shot outcomes used to estimate its empirical risk, with probability at least `1 − δ`:

```
R_ℓ(M) ≤ R̂_{n,S,ℓ}(M) + 2L·√(d/n) + b_S + L·√(log(2/δ)/(2nS)) + √(log(2/δ)/(2n)),
b_S = min{ L/(2√S), λ/(8S) }.
```

`b_S` bounds the bias of the shot-estimated empirical risk, and the next term bounds its fluctuation (McDiarmid's inequality over all `B` outcomes). `M` may depend on the training states and labels, because the sample term holds uniformly over the class. Under `B = nS`, minimizing the sample term plus the shot bias gives three cases:

| Loss | Allocation | Rate of the bound |
|---|---|---|
| (i) convex in the score (`λ = 0`), e.g. `\|p − y\|` | `n = B`, `S = 1` | `B^(−1/2)` |
| (ii) general Lipschitz (`λ = ∞`), e.g. the ramp loss | `n* = 4·√(dB)`, `S* = ¼·√(B/d)` | `B^(−1/4)` |
| (iii) finite `λ`, e.g. `1 − (1 − \|p − y\|)²` | `n* = 4·(L/λ)^(2/3)·d^(1/3)·B^(2/3)`, `S* = B/n*` | `B^(−1/3)` |

The allocation minimizes the sample and shot-bias terms of the guarantee (the terms the bound adds to the empirical risk). To minimize the full guarantee exactly, replace `2L√d` by `2L√d + √(log(2/δ)/2)` in the formulas. The allocation does not minimize the test risk.

## Protocol

All circuit experiments follow a two-stage protocol:

1. **Training.** The circuit parameters are optimized with gradient descent on a squared-hinge surrogate loss, using exact (noiseless) simulator probabilities and gradients computed by automatic differentiation. No shots are used during training, so the trained circuit does not depend on `S` or `B`.
2. **Evaluation.** The empirical risk of the trained circuit is estimated from `S` fresh shots on each of the `n` training states. The population risk is approximated by the exact score risk on held-out test states (500 states; 5000 in Experiment 6).

The main evaluation loss is the absolute score loss `ℓ(p, y) = |p − y|` (`L = 1`, `λ = 0`), which equals the rescaled hinge loss on `[0, 1]`. Experiments 5–7 also use the concave score loss `ℓ_cq(p, y) = 1 − (1 − |p − y|)²` (`L = λ = 2`).

Circuits: 2 qubits (`d = 4`) and 4 qubits (`d = 16`), `RY` angle embedding of the two input features on the first two qubits, two `BasicEntanglerLayers`, read-out of qubit 0. Datasets: nine 2D synthetic benchmarks (three two-moons, two concentric-circles, two Gaussian, two blobs). Experiment 7 instead learns over the full measurement class on Haar-random states, labeled by a random projector of rank `d/2`.

## Experiments

| Notebook section | Experiment | Paper | Description |
|---|---|---|---|
| 3 | Theory | Tables 4, 6 | Bound and allocation functions; closed form vs. numerical minimizer; allocation table. |
| 4 | Exp 0 | – | Empirical Rademacher complexity of the full measurement class for Ginibre mixed states (submitted version). |
| 20 | Exp 0b | Fig. 3 | Rademacher complexity for Ginibre mixed and Haar-random pure states, `d = 4, …, 64`. |
| 10, 19 | Exp 1 | Fig. 4, Table 7 | Gap vs. `n` with `S = 100`; pooled slopes with bootstrap intervals and the noise level of the gap. |
| 11 | Exp 2 | Fig. 5 | Gap vs. `S` with `n = 80`. |
| 12 | Exp 3 | Fig. 6 | Fixed budget `B ∈ {500, 1000, 2000}`, `n` on a log grid, `S = ⌊B/n⌋`. |
| 13, 17 | Exp 4 | Table 8 | Bound-to-gap ratios. Table 8 (largest tested `n` of Experiment 3) is computed at the end of Section 17. |
| 16 | Exp 5 | Fig. 7, Table 9 | Fixed-budget sweep with the concave loss; U-shaped empirical gap and measured shot bias. |
| 18 | Exp 6 | Fig. 8, Table 10 | Larger budgets (`B` up to 42000), 5000 test states, both losses. |
| 21 | Exp 7 | Fig. 9 | Empirical risk minimization over the full measurement class on Haar-random states, `d = 4, …, 64`. |
| 22 | Exp 7b | Fig. 10 | Test risk and certified bound against `n` at fixed `B ∈ {10⁴, 10⁵, 10⁶}`, both losses. |

Section 17 redraws Figures 4–6 from the saved results and rewrites the bound columns of the Experiment 1–4 result files with the current form of Theorem 3.1.

Figure and table numbers refer to the published article (EPJ Quantum Technology, 2026). arXiv version 2 (November 2026) contains Experiments 0–5 and the earlier form of Theorems 3.1 and 3.2, with the shot term `L·√(log(4n/δ)/(2S))`. The grids of Experiments 1–4 were designed with the allocation rule of that version (function `n_star_approx`); all reported bound values use the current theorem.

## Repository contents

```
budget_allocation.py                               bound and allocation (numpy only)
quantum_rademacher_finite_shot_experiments.ipynb   all experiments
results/   per-configuration results (CSV)
tables/    summary tables (CSV)
figures/   figures (PDF and PNG)
requirements.txt
CITATION.cff                                       citation metadata
llms.txt                                           summary for language models
```

Main output files:

| File | Content |
|---|---|
| `tables/closed_form_vs_full_minimizer.csv` | Table 4 |
| `tables/theoretical_allocation_table.csv` | Table 6 |
| `results/hpovm_rademacher_results.csv`, `results/exp0_ensembles.csv` | Experiments 0 and 0b |
| `results/exp1_score_gap_vs_n.csv`, `tables/exp1_pooled_slope.csv`, `tables/exp1_signed_gap.csv` | Experiment 1 |
| `results/exp2_score_gap_vs_S.csv` | Experiment 2 |
| `results/exp3_fixed_budget.csv`, `tables/table8_largest_n.csv` | Experiment 3 and Table 8 |
| `results/exp4_tightness_at_allocation.csv`, `tables/exp4_tightness_summary.csv` | Experiment 4 (configurations of the submitted version) |
| `results/all_vqc_results_combined.csv`, `tables/validity_summary.csv` | Experiments 1–4 combined, and the validity check |
| `results/exp5_concave_ushape_raw.csv`, `results/exp5_concave_ushape_summary.csv`, `tables/exp5_empirical_minimizer.csv` | Experiment 5 and Table 9 |
| `results/exp6_nonvacuous_raw.csv`, `results/exp6_nonvacuous_summary.csv`, `tables/exp6_fixed_budget_table.csv` | Experiment 6 and Table 10 |
| `results/exp7_full_class_raw.csv`, `results/exp7_full_class_summary.csv` | Experiment 7 |
| `results/exp7b_fixed_budget_raw.csv`, `results/exp7b_fixed_budget_summary.csv`, `tables/exp7b_fixed_budget.csv` | Experiment 7b |

## Installation

```bash
pip install -r requirements.txt
```

The results were produced with Python 3.10 and the versions pinned in `requirements.txt`. The notebook uses `lightning.qubit` and falls back to `default.qubit` if it is not available.

## Usage

```bash
jupyter notebook quantum_rademacher_finite_shot_experiments.ipynb
```

Run the cells from top to bottom. Run-mode flags are in the first code cell:

- `FAST_MODE = True` (default): reduced seed counts; this mode was used for the paper.
- `SMOKE_TEST = True`: minimal grid for a quick end-to-end check.
- `FAST_MODE = False` and `SMOKE_TEST = False`: larger seed counts and more training steps.

Experiments 5 and 6 depend only on the setup, theory, dataset, model, evaluation, and runner cells (sections 1–9), so they can be run without re-running Experiments 0–4. Section 17 uses only the saved results. The saved notebook has no cell outputs; all results are in `results/`, `tables/` and `figures/`.

Outputs are written to `figures/`, `tables/`, and `results/`. The global seed is `GLOBAL_SEED = 42` and the confidence parameter is `δ = 0.05`.

## FAQ

**How many shots per training state should I use?**
It depends on the loss. If the loss is convex in the predicted probability, shot noise does not bias the empirical risk downward, and the bound is smallest with one shot per state and as many states as the budget allows. For other losses, use the allocation of Theorem 3.2 (`budget_allocation.py`).

**Does the bound apply to variational quantum circuits?**
Yes. The bound holds uniformly over all two-outcome measurements `0 ≤ M ≤ I`, which include every parameterized circuit followed by a binary read-out. It is distribution-free, so for small circuits on structured data it is conservative.

**Does it apply when the circuit is trained with shot-based gradients?**
Yes, if the empirical risk of the returned model is measured with new shots after training. The shots used in training add to the total cost but do not enter the bound.

**Does the allocation minimize the test error?**
No. It targets the guarantee, which can be computed before an experiment. When training does not use shots, the test risk depends only on `n`.

**What is `d`?**
The dimension of the Hilbert space of the data states, `d = 2^q` for `q` qubits.

**Keywords:** quantum machine learning, generalization bound, finite-shot estimation, shot noise, measurement budget, shot allocation, Rademacher complexity, variational quantum circuits, quantum classifier, NISQ, learning theory, PennyLane.

## Citation

```bibtex
@article{catak2026measurementbudget,
  title         = {Measurement-budget allocation in quantum learning with finite-shot generalization guarantees},
  author        = {Catak, Ferhat Ozgur},
  journal       = {EPJ Quantum Technology},
  year          = {2026},
  doi           = {10.1140/epjqt/s40507-026-00623-7},
  url           = {https://doi.org/10.1140/epjqt/s40507-026-00623-7},
  eprint        = {2608.24891},
  archivePrefix = {arXiv}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
