"""Finite-shot generalization bound and measurement-budget allocation for quantum classifiers.

Reference implementation of Theorems 3.1 and 3.2 of

    F. O. Catak, "Measurement-Budget Allocation in Quantum Learning with
    Finite-Shot Generalization Guarantees", arXiv:2608.24891.

A binary quantum classifier is a measurement operator 0 <= M <= I with score
p = Tr(M rho). Its empirical risk is estimated from S shots on each of n training
states, so the measurement budget is B = n * S. For a loss that is L-Lipschitz in
the score and lambda-weakly convex (ell(p, y) + (lambda/2) p^2 convex in p), with
probability at least 1 - delta,

    R(M) <= R_hat_{n,S}(M) + 2 L sqrt(d/n) + b_S
            + L sqrt(log(2/delta) / (2 n S)) + sqrt(log(2/delta) / (2 n)),

    b_S = min{ L / (2 sqrt(S)), lambda / (8 S) }   (b_S = 0 if lambda = 0).

Common losses:
    absolute loss |p - y|            L = 1,     lambda = 0    (convex in the score)
    concave loss 1 - (1 - |p - y|)^2 L = 2,     lambda = 2
    ramp (margin) loss, margin gamma L = 2/gamma, lambda = inf

Usage:
    python budget_allocation.py --budget 10000 --dim 16 --loss absolute
    python budget_allocation.py --budget 10000 --dim 16 --L 2 --lam 2

Requires only numpy.
"""
import argparse
import math

import numpy as np

LOSSES = {
    "absolute": (1.0, 0.0),
    "concave": (2.0, 2.0),
    "lipschitz": (1.0, math.inf),
}


def sample_term(n, d, L=1.0):
    """Sample term 2 L sqrt(d/n)."""
    return 2 * L * np.sqrt(d / np.asarray(n, dtype=float))


def shot_bias_term(S, L=1.0, lam=0.0):
    """Shot-bias term b_S = min{L/(2 sqrt S), lam/(8S)} (Lemma 3.1); 0 if lam = 0."""
    S = np.asarray(S, dtype=float)
    if lam == 0:
        return np.zeros_like(S)
    b = L / (2 * np.sqrt(S))
    if np.isfinite(lam):
        b = np.minimum(b, lam / (8 * S))
    return b


def shot_fluctuation_term(n, S, delta=0.05, L=1.0):
    """Shot-fluctuation term L sqrt(log(2/delta)/(2nS)); depends only on B = nS."""
    return L * np.sqrt(np.log(2 / delta) / (2 * np.asarray(n, dtype=float) * S))


def confidence_term(n, delta=0.05):
    """Confidence term sqrt(log(2/delta)/(2n))."""
    return np.sqrt(np.log(2 / delta) / (2 * np.asarray(n, dtype=float)))


def generalization_bound(n, S, d, delta=0.05, L=1.0, lam=0.0):
    """Sum of the four terms that Theorem 3.1 adds to the empirical risk."""
    return (sample_term(n, d, L) + shot_bias_term(S, L, lam)
            + shot_fluctuation_term(n, S, delta, L) + confidence_term(n, delta))


def optimal_n(B, d, L=1.0, lam=0.0):
    """Closed-form allocation of Theorem 3.2 (continuous n, clipped to [1, B]).

    (i)   lam = 0 (convex in the score):  n = B, S = 1,               rate B^(-1/2)
    (ii)  lam = inf (general Lipschitz):  n* = 4 sqrt(d B),           rate B^(-1/4)
    (iii) 0 < lam <= 4L:                  n* = 4 (L/lam)^(2/3) d^(1/3) B^(2/3), rate B^(-1/3)
    For 4L < lam < inf, both bias bounds are active over the range of S, and the
    minimizer is whichever of the (ii) and (iii) allocations gives the smaller value
    of the sample term plus the shot bias.
    """
    if lam == 0:
        return float(B)
    n_ii = float(min(4 * np.sqrt(d * B), B))
    if not np.isfinite(lam):
        return n_ii
    n_iii = float(min(4 * (L / lam) ** (2 / 3) * d ** (1 / 3) * B ** (2 / 3), B))
    if lam <= 4 * L:
        return n_iii
    G = lambda n: float(sample_term(n, d, L) + shot_bias_term(B / n, L, lam))
    return n_ii if G(n_ii) < G(n_iii) else n_iii


def allocate(B, d, delta=0.05, L=1.0, lam=0.0):
    """Integer allocation (n, S) with n * S <= B, and the bound of Theorem 3.1 there."""
    S = max(1, int(round(B / optimal_n(B, d, L, lam))))
    n = B // S
    return n, S, float(generalization_bound(n, S, d, delta, L, lam))


def main():
    ap = argparse.ArgumentParser(description="Split a measurement budget B = n*S between "
                                 "training states n and shots per state S (Theorem 3.2).")
    ap.add_argument("--budget", "-B", type=int, required=True, help="total number of shots B")
    ap.add_argument("--dim", "-d", type=int, required=True, help="Hilbert-space dimension d")
    ap.add_argument("--loss", choices=sorted(LOSSES), default="absolute",
                    help="preset (L, lambda); overridden by --L and --lam")
    ap.add_argument("--L", type=float, help="Lipschitz constant of the loss in the score")
    ap.add_argument("--lam", type=float, help="curvature constant lambda (use inf for none)")
    ap.add_argument("--delta", type=float, default=0.05, help="confidence parameter")
    a = ap.parse_args()
    L, lam = LOSSES[a.loss]
    L = a.L if a.L is not None else L
    lam = a.lam if a.lam is not None else lam
    n, S, bound = allocate(a.budget, a.dim, a.delta, L, lam)
    print(f"B = {a.budget}, d = {a.dim}, L = {L}, lambda = {lam}, delta = {a.delta}")
    print(f"training states n = {n}, shots per state S = {S}")
    print(f"generalization bound (added to the empirical risk) = {bound:.3f}")


if __name__ == "__main__":
    main()
