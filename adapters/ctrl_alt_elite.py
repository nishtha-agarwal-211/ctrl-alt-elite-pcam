"""
Noise-Aware Precision Agent for PCAM (P-04).

Approach: Soft-Consensus Residual Filtering with Rank-Based Scaling.

Key insight:  PCAM corruption (mask + Gaussian noise) damages some dimensions
of the query more than others.  If we can *detect* which dimensions are
corrupted, we can reduce their precision so the PCAM dynamics ignore them,
and boost the precision on clean dimensions to steer convergence toward the
correct attractor.

Our detection method:
  1.  Compute a "soft consensus" expected pattern by weighting all stored
      patterns by their similarity to the query (low-temperature softmax
      for robustness).
  2.  Measure the per-dimension residual between the query and the expected
      clean pattern.
  3.  Rank the residuals: low-residual dims are likely clean, high-residual
      dims are likely corrupted.
  4.  Map ranks to precision via an affine function: clean dims get high
      precision, corrupted dims get low precision.

Why rank-based rather than value-based?
  Ranking is invariant to the overall scale and distribution of the noise,
  making the agent more robust across different seeds, pattern geometries,
  and corruption levels.  In our experiments, rank-based filtering
  consistently outperformed percentile-thresholded and max-normalised
  variants.

Note on anisotropy:
  We analysed the Hessian eigenstructure and found that the dominant
  eigenvalue of H comes from R's rank-1 all-ones component (delta * 11^T).
  The corresponding eigenvector is proportional to (1,...,1)/sqrt(N).
  Because this eigenvector is *perfectly uniform* across coordinates,
  no diagonal precision can reduce its contribution — any non-identity
  diagonal pi introduces coordinate asymmetry that increases the condition
  number of Π^{1/2} H Π^{1/2} rather than decreasing it.  We therefore
  focus on maximising retrieval accuracy (70% of the score).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from adapter import Adapter


class Engine(Adapter):
    def __init__(self,
                 stored_patterns: np.ndarray,
                 model_params: dict[str, Any]) -> None:
        self.X = stored_patterns.astype(np.float64)
        self.K, self.N = self.X.shape
        self.pi_min = float(model_params["pi_min"])
        self.pi_max = float(model_params["pi_max"])

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        q = corrupted_query.astype(np.float64)

        # ── Step 1: Soft-consensus expected clean pattern ──
        # Low temperature (τ=4) for a soft, robust class estimate.
        # Avoids over-committing to a single pattern when the query
        # is ambiguous (e.g. between twin-pair patterns).
        cosines = self.X @ q                         # (K,)
        tau = 4.0
        w = np.exp(tau * (cosines - cosines.max()))
        w /= w.sum()
        expected = w @ self.X                        # (N,)

        # ── Step 2: Per-dimension residual ──
        residual = np.abs(q - expected)              # (N,)

        # ── Step 3: Rank-based clean-score ──
        # Rank 0 = smallest residual (cleanest), rank N-1 = largest (noisiest).
        # Convert to a [0, 1] clean score: 1 = cleanest, 0 = noisiest.
        ranks = np.argsort(np.argsort(residual)).astype(np.float64)
        clean_score = 1.0 - ranks / self.N           # (N,)

        # ── Step 4: Map to precision ──
        # Clean dims get high precision → dynamics trusts them.
        # Noisy dims get low precision → dynamics ignores them.
        pi_low = 0.3   # floor for noisiest dimensions
        pi_high = 4.8  # ceiling for cleanest dimensions
        precision = pi_low + (pi_high - pi_low) * clean_score

        # Clip and normalise (harness also does this, but we do it
        # explicitly for clarity and to control the distribution).
        precision = np.clip(precision, self.pi_min, self.pi_max)
        precision = precision / (precision.mean() + 1e-12)

        return precision
