# Team Ctrl Alt Elite — PCAM Precision Agent (P-04)

## Approach: Soft-Consensus Residual Filtering with Rank-Based Scaling

### Core Insight

PCAM corruption (mask + Gaussian noise) damages some query dimensions more than
others. By *detecting* which dimensions are corrupted and reducing their
precision, we let the PCAM dynamics ignore noisy components and focus on clean
ones — steering convergence toward the correct attractor.

### Algorithm (3 steps, all inference-time)

1. **Soft-Consensus Expected Pattern** — Weight all stored patterns by their
   cosine similarity to the corrupted query using a low-temperature softmax
   (τ = 4). This produces a robust "expected clean pattern" without
   over-committing to a single class — critical when twin-pair patterns create
   ambiguity.

2. **Rank-Based Residual Scoring** — Compute the per-dimension absolute
   residual between the query and the expected pattern, then *rank* the
   residuals. Low-rank dimensions (small residual) are likely clean; high-rank
   dimensions (large residual) are likely corrupted. Ranking, rather than
   thresholding or max-normalisation, makes the scoring invariant to scale and
   noise distribution — essential for multi-seed robustness.

3. **Affine Precision Mapping** — Map the rank-based clean score to precision
   via `π = 0.3 + 4.5 × clean_score`. Clean dimensions get ~4.8× weight,
   corrupted dimensions get ~0.3× weight. The harness clips and
   mean-normalises.

### Why This Works

- **Noise suppression**: Corrupted dimensions contribute misleading gradient
  terms that push the PCAM state toward wrong attractors. Reducing their
  precision removes this interference.
- **Signal amplification**: Clean dimensions carry the true pattern direction.
  Boosting their precision accelerates convergence to the correct equilibrium.
- **Robustness**: Rank-based scoring is distribution-free and seed-agnostic —
  the agent doesn't memorise any particular pattern set or R matrix.

## Dependencies

- NumPy (only dependency beyond the standard library)

## Setup & Run

```bash
cd bench-p04-pcam
pip install -r requirements.txt

# Quick self-check
python self_check.py --adapter adapters.ctrl_alt_elite:Engine --quick

# Full evaluation
python self_check.py --adapter adapters.ctrl_alt_elite:Engine

# Multi-seed run with report
python run.py --adapter adapters.ctrl_alt_elite:Engine \
    --seeds 7 13 31 97 211 503 1009 --out report.json
```

## Results

### Self-Check (5 seeds, full evaluation)

| Seed | Π=I Accuracy | Agent Accuracy | Δ       | Spread |
|------|-------------|----------------|---------|--------|
| 42   | 0.873       | 0.925          | +0.052  | 0.17×  |
| 101  | 0.788       | 0.929          | +0.141  | 0.17×  |
| 202  | 0.701       | 0.921          | +0.220  | 0.17×  |
| 303  | 0.795       | 0.913          | +0.119  | 0.17×  |
| 404  | 0.717       | 0.913          | +0.196  | 0.17×  |

**Mean Δ = +0.146** · Min Δ = +0.052 · No per-seed regressions

### Extended Evaluation (7 recommended seeds)

| Seed | Π=I  | Agent | Δ      |
|------|------|-------|--------|
| 7    | 0.752| 0.932 | +0.180 |
| 13   | 0.869| 0.912 | +0.043 |
| 31   | 0.769| 0.907 | +0.137 |
| 97   | 0.829| 0.927 | +0.097 |
| 211  | 0.861| 0.943 | +0.081 |
| 503  | 0.871| 0.925 | +0.055 |
| 1009 | 0.820| 0.933 | +0.113 |

**Mean Δ = +0.101** · Min Δ = +0.043 · **Score: 70 / 90**

## Design Note: Connection to the Paper

### Why Not Hessian-Based Isotropisation?

We performed a thorough eigenanalysis of the PCAM Hessian and discovered that
the dominant eigenvalue (~6.9) has its eigenvector in the all-ones direction
`(1, …, 1) / √N`, with correlation **1.0000** to the uniform vector.

This is a structural property of `R = αI + γL + δ·11^T`: the rank-1 `δ·11^T`
term creates an eigenvalue gap that cannot be resolved by any *diagonal*
precision matrix. The Hessian diagonal is nearly flat (range [0.77, 0.80]),
making the Jacobi preconditioner (`π_j ∝ 1/h_jj`) effectively identical to
Π = I.

Our corruption-detection approach instead exploits the noise *structure* —
the fact that mask + Gaussian corruption has identifiable signatures in
residual space — to directly improve retrieval without relying on Hessian
diagonal variation.
