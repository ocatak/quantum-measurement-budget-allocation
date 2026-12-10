# Measurement-Budget Allocation in Quantum Learning

Code, generated data, and figures for the paper:

> **Measurement-Budget Allocation in Quantum Learning with Finite-Shot Generalization Guarantees**
> F. Ozgur Catak, University of Stavanger.
> arXiv: [2608.24891](https://arxiv.org/abs/2608.24891)

The repository implements the finite-shot generalization bound (Theorem 3.1), the closed-form measurement-budget allocation (Theorem 3.2), and the experiments reported in the paper (Experiments 0–7).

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

The allocation minimizes the guarantee (the terms the bound adds to the empirical risk). It does not minimize the test risk.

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

Figure and table numbers refer to the revised manuscript (December 2026). arXiv version 2 (November 2026) contains Experiments 0–5 and the earlier form of Theorems 3.1 and 3.2, with the shot term `L·√(log(4n/δ)/(2S))`. The grids of Experiments 1–4 were designed with the allocation rule of that version (function `n_star_approx`); all reported bound values use the current theorem.

## Repository contents

```
quantum_rademacher_finite_shot_experiments.ipynb   all experiments
results/   per-configuration results (CSV)
tables/    summary tables (CSV)
figures/   figures (PDF and PNG)
requirements.txt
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

## Citation

```bibtex
@misc{catak2026measurementbudget,
  title         = {Measurement-Budget Allocation in Quantum Learning with Finite-Shot Generalization Guarantees},
  author        = {Catak, Ferhat Ozgur},
  year          = {2026},
  eprint        = {2608.24891},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2608.24891}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
