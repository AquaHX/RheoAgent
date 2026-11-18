# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Adaptive / Prioritized Sampler for Domain Randomization.

Based on the idea of Adaptive Domain Randomization (Mehta et al., CoRL 2020):
Record per-episode performance (collection rate) for each parameter combination,
fit a Gaussian Mixture Model (GMM) to the high-error region, and mix GMM samples
with uniform samples to increase training coverage in difficult parameter regimes.

Usage:
    from rheo_env.adaptive_sampler import AdaptiveSampler

    sampler = AdaptiveSampler(dr_cfg)

    # On episode end, record result:
    sampler.record(params_dict, collection_rate)

    # On env reset, sample new parameters:
    rho, mu, ys, fi, fr = sampler.sample(n_envs)
"""

from __future__ import annotations

import numpy as np
from collections import deque
from typing import TYPE_CHECKING, Dict, Tuple, Optional

if TYPE_CHECKING:
    from rheo_env.domain_randomization import DomainRandomizationCfg


class AdaptiveSampler:
    """GMM-based prioritized sampler for 5D physics parameter space.

    Maintains a rolling buffer of (normalized_params, error) tuples.
    Periodically fits a GMM to the high-error samples, then samples
    new parameters as a mixture of uniform exploration and GMM exploitation.

    Parameter space (internal normalized [0, 1]):
        dim 0: rho        — linear in [rho_lo, rho_hi]
        dim 1: mu         — log or linear according to dr_cfg.mu_log_scale
        dim 2: yield_stress — linear in [ys_lo, ys_hi]
        dim 3: flow_index  — linear in [fi_lo, fi_hi]
        dim 4: wall parameter — Pouring slip length, or Coulomb friction for
               Gather/SweepOff, in [lo, hi]
    """

    # Parameter names for logging
    PARAM_NAMES = ["rho", "mu", "yield_stress", "flow_index", "friction"]

    def __init__(
        self,
        dr_cfg: "DomainRandomizationCfg",
    ):
        self.cfg = dr_cfg
        # Physical-space ranges (used for normalization / denormalization)
        self._rho_range = dr_cfg.rho_range
        self._mu_log_scale = bool(getattr(dr_cfg, "mu_log_scale", True))
        if self._mu_log_scale:
            self._mu_sampling_range = (
                np.log(max(dr_cfg.mu_range[0], 1e-9)),
                np.log(max(dr_cfg.mu_range[1], 1e-9)),
            )
        else:
            self._mu_sampling_range = tuple(dr_cfg.mu_range)
        self._ys_range = dr_cfg.yield_stress_range
        self._fi_range = dr_cfg.flow_index_range
        self._fr_range = tuple(
            getattr(dr_cfg, "slip_length_range", None)
            or dr_cfg.friction_range
        )
        self._fr_log_scale = bool(
            getattr(dr_cfg, "slip_length_log_scale", False)
            if getattr(dr_cfg, "slip_length_range", None) is not None
            else getattr(dr_cfg, "friction_log_scale", False)
        )
        if self._fr_log_scale:
            if self._fr_range[0] <= 0.0:
                raise ValueError(
                    f"Log-scale wall-parameter range must be positive: {self._fr_range}"
                )
            self._fr_sampling_range = (
                np.log(self._fr_range[0]),
                np.log(self._fr_range[1]),
            )
        else:
            self._fr_sampling_range = self._fr_range

        # Collect all ranges for vectorized ops — order matches PARAM_NAMES
        # Mu uses the configured sampling space; all other dimensions are linear.
        self._lo = np.array([
            self._rho_range[0],
            self._mu_sampling_range[0],
            self._ys_range[0],
            self._fi_range[0],
            self._fr_sampling_range[0],
        ], dtype=np.float64)
        self._hi = np.array([
            self._rho_range[1],
            self._mu_sampling_range[1],
            self._ys_range[1],
            self._fi_range[1],
            self._fr_sampling_range[1],
        ], dtype=np.float64)
        self._span = self._hi - self._lo
        # Avoid division by zero for degenerate ranges
        self._span = np.where(self._span > 0, self._span, 1.0)

        # Rolling buffer: each entry is (norm_params_5d, error, collection_rate, error_target)
        self._buffer: deque = deque(maxlen=dr_cfg.buffer_size)

        # GMM model (lazy-initialized after enough samples)
        self._gmm = None
        self._gmm_fitted = False

        # Counters
        self._total_episodes = 0
        self._episodes_since_update = 0

        # Statistics for logging
        self._last_mean_error: float = 0.0
        self._last_high_error_frac: float = 0.0
        self._last_gmm_n_components: int = 0

        # TensorBoard histogram writer (lazy-initialized via set_log_dir)
        self._tb_writer = None
        self._log_dir: Optional[str] = None

        print(f"[AdaptiveSampler] Initialized:")
        print(f"  exploration_ratio: {dr_cfg.exploration_ratio}")
        print(f"  buffer_size: {dr_cfg.buffer_size}")
        print(f"  update_interval: {dr_cfg.update_interval}")
        print(f"  error_threshold: {dr_cfg.error_threshold}")
        print(f"  n_components: {dr_cfg.n_components}")
        print(f"  target_collection_rate: {dr_cfg.target_collection_rate}")
        print(f"  dynamic_target_collection_rate: {dr_cfg.dynamic_target_collection_rate}")
        print(f"  min_samples_for_gmm: {dr_cfg.min_samples_for_gmm}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_log_dir(self, log_dir: str) -> None:
        """Set the TensorBoard log directory for histogram logging.

        A ``SummaryWriter`` is created lazily on the first call to
        :meth:`log_histograms` so that the import only happens when needed.
        """
        self._log_dir = log_dir

    def state_dict(self) -> Dict[str, object]:
        """Serialize the adaptive curriculum for checkpoint continuation."""
        return {
            "version": 1,
            "lo": self._lo.copy(),
            "hi": self._hi.copy(),
            "buffer": [
                (norm.copy(), float(error), float(rate), float(target))
                for norm, error, rate, target in self._buffer
            ],
            "gmm": self._gmm,
            "gmm_fitted": self._gmm_fitted,
            "total_episodes": self._total_episodes,
            "episodes_since_update": self._episodes_since_update,
            "last_mean_error": self._last_mean_error,
            "last_high_error_frac": self._last_high_error_frac,
            "last_gmm_n_components": self._last_gmm_n_components,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore a curriculum checkpoint after validating parameter ranges."""
        if int(state.get("version", 0)) != 1:
            raise ValueError("Unsupported AdaptiveSampler checkpoint version")
        if not np.allclose(np.asarray(state["lo"]), self._lo) or not np.allclose(
            np.asarray(state["hi"]), self._hi
        ):
            raise ValueError(
                "AdaptiveSampler checkpoint parameter ranges do not match current config"
            )

        self._buffer.clear()
        for norm, error, rate, target in state.get("buffer", []):
            self._buffer.append(
                (
                    np.asarray(norm, dtype=np.float64).copy(),
                    float(error),
                    float(rate),
                    float(target),
                )
            )
        self._gmm = state.get("gmm")
        self._gmm_fitted = bool(state.get("gmm_fitted", False)) and self._gmm is not None
        self._total_episodes = int(state.get("total_episodes", len(self._buffer)))
        self._episodes_since_update = int(state.get("episodes_since_update", 0))
        self._last_mean_error = float(state.get("last_mean_error", 0.0))
        self._last_high_error_frac = float(state.get("last_high_error_frac", 0.0))
        self._last_gmm_n_components = int(state.get("last_gmm_n_components", 0))

    def _get_tb_writer(self):
        """Lazy-initialize the TensorBoard writer."""
        if self._tb_writer is None and self._log_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb_writer = SummaryWriter(log_dir=self._log_dir, flush_secs=30)
            except Exception:
                pass
        return self._tb_writer

    def record(self, params: Dict[str, float], collection_rate: float) -> None:
        """Record an episode result.

        Args:
            params: Dict with keys "rho", "mu", "yield_stress", "flow_index", "friction"
                    in **physical** units.
            collection_rate: Fraction of particles inside the target region [0, 1].
        """
        self.record_batch([(params, collection_rate)])

    def record_batch(
        self,
        records: list[tuple[Dict[str, float], float]],
    ) -> None:
        """Record episodes completed in the same environment step."""
        if not records:
            return

        error_target = self._get_error_target()
        previous_total = self._total_episodes
        for params, collection_rate in records:
            error = max(0.0, error_target - collection_rate)
            norm = self._normalize(params)
            self._buffer.append((norm, error, collection_rate, error_target))

        self._total_episodes += len(records)
        self._episodes_since_update += len(records)

        if self._episodes_since_update >= self.cfg.update_interval:
            self._update_gmm()
            self._episodes_since_update %= self.cfg.update_interval

        crossed_log_interval = (
            previous_total // self.cfg.log_interval
            < self._total_episodes // self.cfg.log_interval
        )
        if crossed_log_interval:
            writer = self._get_tb_writer()
            if writer is not None:
                self.log_histograms(writer, self._total_episodes)

    def sample(
        self,
        n_envs: int,
        return_source: bool = False,
    ):
        """Sample physics parameters for *n_envs* environments.

        Args:
            n_envs: Number of parameter sets to draw.
            return_source: If True, additionally return a (n_envs,) array of
                source labels ("uniform" / "gmm") aligned with the sample order.

        Returns:
            Tuple of (rho, mu, yield_stress, flow_index, friction),
            each np.ndarray of shape (n_envs,) in **physical** units.
            When ``return_source=True``, append a (n_envs,) np.ndarray of dtype=object
            with values in {"uniform", "gmm"}.
        """
        if not self._gmm_fitted or n_envs == 0:
            phys = self._uniform_sample(n_envs)
            if return_source:
                src = np.array(["uniform"] * n_envs, dtype=object)
                return (*phys, src)
            return phys

        alpha = self._effective_exploration_ratio()
        n_explore = max(1, int(round(n_envs * alpha)))  # at least 1 uniform
        n_exploit = n_envs - n_explore

        # Uniform part
        uniform_norm = self._uniform_sample_norm(n_explore)

        # GMM part
        if n_exploit > 0:
            gmm_norm = self._gmm_sample_norm(n_exploit)
            combined_norm = np.concatenate([uniform_norm, gmm_norm], axis=0)
            sources = np.array(
                ["uniform"] * n_explore + ["gmm"] * n_exploit, dtype=object
            )
        else:
            combined_norm = uniform_norm
            sources = np.array(["uniform"] * n_explore, dtype=object)

        # Shuffle so the split is not obvious to the env (sync sources too)
        order = np.random.permutation(combined_norm.shape[0])
        combined_norm = combined_norm[order]
        sources = sources[order]

        phys = self._denormalize_batch(combined_norm)
        if return_source:
            return (*phys, sources)
        return phys

    def _effective_exploration_ratio(self) -> float:
        """Compute the effective exploration ratio, optionally adapted.

        When ``adaptive_exploration`` is enabled and
        ``high_error_frac > high_error_alarm``, the ratio is linearly
        interpolated from ``exploration_ratio`` up to ``max_exploration_ratio``.
        """
        alpha = self.cfg.exploration_ratio
        if (
            getattr(self.cfg, "adaptive_exploration", False)
            and self._last_high_error_frac > getattr(self.cfg, "high_error_alarm", 0.3)
        ):
            alarm = self.cfg.high_error_alarm
            max_alpha = getattr(self.cfg, "max_exploration_ratio", 0.6)
            t = min(1.0, (self._last_high_error_frac - alarm) / max(1.0 - alarm, 1e-6))
            alpha = self.cfg.exploration_ratio + t * (max_alpha - self.cfg.exploration_ratio)
        return alpha

    def _get_error_target(self) -> float:
        """Return static or rolling performance target used to compute error."""
        static_target = float(self.cfg.target_collection_rate)
        if not getattr(self.cfg, "dynamic_target_collection_rate", False):
            return static_target

        # Keep the early phase stable until the buffer has enough signal.
        if len(self._buffer) < self.cfg.min_samples_for_gmm:
            return static_target

        window = max(1, int(getattr(self.cfg, "dynamic_target_window", 200)))
        margin = float(getattr(self.cfg, "dynamic_target_margin", self.cfg.error_threshold))
        min_target = float(getattr(self.cfg, "dynamic_target_min", 0.0))
        recent = list(self._buffer)[-window:]
        recent_rates = np.array([entry[2] for entry in recent], dtype=np.float64)
        dynamic_target = float(recent_rates.mean() + margin)
        return float(np.clip(dynamic_target, min_target, static_target))

    def get_stats(self) -> Dict[str, float]:
        """Return current statistics for TensorBoard logging.

        All keys use "/" so that rsl_rl logs them directly (no "Episode/" prefix).

        Scalar groups:
            adaptive_sampler/  — general counters and error stats
            adaptive_sampler/gmm_focus_*  — GMM weighted mean per param (physical units)
            adaptive_sampler/gmm_spread_* — GMM weighted std per param (physical units)
            adaptive_sampler/gmm_weight_* — per-component mixing weight
        """
        stats: Dict[str, float] = {
            "adaptive_sampler/total_episodes": float(self._total_episodes),
            "adaptive_sampler/buffer_size": float(len(self._buffer)),
            "adaptive_sampler/mean_error": self._last_mean_error,
            "adaptive_sampler/high_error_frac": self._last_high_error_frac,
            "adaptive_sampler/gmm_fitted": float(self._gmm_fitted),
            "adaptive_sampler/gmm_n_components": float(self._last_gmm_n_components),
            "adaptive_sampler/effective_exploration_ratio": self._effective_exploration_ratio(),
            "adaptive_sampler/error_target": self._get_error_target(),
        }

        # Buffer-level collection rate stats
        if len(self._buffer) > 0:
            all_errors = np.array([e[1] for e in self._buffer])
            all_rates = np.array([e[2] for e in self._buffer])
            all_targets = np.array([e[3] for e in self._buffer])
            stats["adaptive_sampler/mean_collection_rate"] = float(all_rates.mean())
            stats["adaptive_sampler/mean_error_target"] = float(all_targets.mean())
            # Recent window (last 50 episodes)
            recent = list(self._buffer)[-50:]
            recent_errors = np.array([e[1] for e in recent])
            recent_rates = np.array([e[2] for e in recent])
            stats["adaptive_sampler/recent_mean_error"] = float(recent_errors.mean())
            stats["adaptive_sampler/recent_mean_collection_rate"] = float(recent_rates.mean())

        # GMM distribution details (physical units)
        if self._gmm_fitted and self._gmm is not None:
            gmm = self._gmm
            weights = gmm.weights_                      # (K,)
            means_norm = gmm.means_                     # (K, 5)
            covars_norm = gmm.covariances_              # (K, 5, 5) for 'full'

            # Per-component weights
            for k in range(len(weights)):
                stats[f"adaptive_sampler/gmm_weight_{k}"] = float(weights[k])

            # Weighted mean across all components → denormalize to physical
            weighted_mean_norm = (weights[:, np.newaxis] * means_norm).sum(axis=0)  # (5,)
            phys_mean = self._norm_to_physical_vector(weighted_mean_norm)

            # Weighted variance across components (law of total variance)
            # Var = E[Var_k] + Var[Mean_k]
            diag_vars = np.array([np.diag(covars_norm[k]) for k in range(len(weights))])  # (K, 5)
            e_var = (weights[:, np.newaxis] * diag_vars).sum(axis=0)
            var_mean = (weights[:, np.newaxis] * (means_norm - weighted_mean_norm) ** 2).sum(axis=0)
            total_var_norm = e_var + var_mean  # (5,)
            phys_std = self._norm_std_to_physical(np.sqrt(np.maximum(total_var_norm, 0.0)))

            for i, name in enumerate(self.PARAM_NAMES):
                stats[f"adaptive_sampler/gmm_focus_{name}"] = phys_mean[i]
                stats[f"adaptive_sampler/gmm_spread_{name}"] = phys_std[i]

        return stats

    def log_histograms(self, writer, iteration: int) -> None:
        """Write parameter distribution histograms to a TensorBoard SummaryWriter.

        Call this periodically (e.g. every log_interval episodes) with a
        ``torch.utils.tensorboard.SummaryWriter`` instance.

        Logs:
            - Recent buffer params (physical units) per dimension
            - High-error sample params per dimension
            - GMM sample preview per dimension
        """
        if writer is None or len(self._buffer) < 10:
            return

        all_params = np.array([entry[0] for entry in self._buffer])
        all_errors = np.array([entry[1] for entry in self._buffer])

        # Denormalize for human-readable histograms
        phys_params = self._denormalize_matrix(all_params)  # (N, 5) physical

        for i, name in enumerate(self.PARAM_NAMES):
            writer.add_histogram(f"adaptive_sampler/buffer_{name}", phys_params[:, i], iteration)

        # High-error subset
        high_mask = all_errors >= self.cfg.error_threshold
        if high_mask.sum() >= 5:
            high_phys = phys_params[high_mask]
            for i, name in enumerate(self.PARAM_NAMES):
                writer.add_histogram(f"adaptive_sampler/high_error_{name}", high_phys[:, i], iteration)

        # GMM sample preview (generate 500 samples)
        if self._gmm_fitted and self._gmm is not None:
            preview_norm = self._gmm_sample_norm(500)
            preview_phys = self._denormalize_matrix(preview_norm)
            for i, name in enumerate(self.PARAM_NAMES):
                writer.add_histogram(f"adaptive_sampler/gmm_preview_{name}", preview_phys[:, i], iteration)

    # ------------------------------------------------------------------
    # Internal: physical-space helpers for stats
    # ------------------------------------------------------------------

    def _norm_to_physical_vector(self, norm: np.ndarray) -> list:
        """Convert a single normalized [0,1]^5 vector to physical-unit list.

        Returns [rho, mu, yield_stress, flow_index, friction].
        """
        raw = norm * self._span + self._lo
        return [
            float(raw[0]),              # rho
            float(np.exp(raw[1]) if self._mu_log_scale else raw[1]),
            float(raw[2]),              # yield_stress
            float(raw[3]),              # flow_index
            float(np.exp(raw[4]) if self._fr_log_scale else raw[4]),
        ]

    def _norm_std_to_physical(self, norm_std: np.ndarray) -> list:
        """Approximate physical-unit std from normalized std.

        For linear params: phys_std = norm_std * span.
        For log-scale mu: uses first-order approximation around the mean.
        """
        phys_std = norm_std * self._span
        # For log-scale mu, approximate: sigma_mu ~= exp(mean) * sigma_log_mu.
        if self._mu_log_scale and self._gmm is not None and self._gmm_fitted:
            weighted_mean_log_mu = (self._gmm.weights_[:, np.newaxis] * self._gmm.means_).sum(axis=0)[1]
            mean_log_mu = weighted_mean_log_mu * self._span[1] + self._lo[1]
            phys_std[1] = float(np.exp(mean_log_mu) * norm_std[1] * self._span[1])
        if self._fr_log_scale and self._gmm is not None and self._gmm_fitted:
            weighted_mean_log_wall = (self._gmm.weights_[:, np.newaxis] * self._gmm.means_).sum(axis=0)[4]
            mean_log_wall = weighted_mean_log_wall * self._span[4] + self._lo[4]
            phys_std[4] = float(np.exp(mean_log_wall) * norm_std[4] * self._span[4])
        return [float(s) for s in phys_std]

    def _denormalize_matrix(self, norm_batch: np.ndarray) -> np.ndarray:
        """Denormalize (N, 5) to physical units."""
        raw = norm_batch * self._span[np.newaxis, :] + self._lo[np.newaxis, :]
        phys = raw.copy()
        if self._mu_log_scale:
            phys[:, 1] = np.exp(raw[:, 1])
        if self._fr_log_scale:
            phys[:, 4] = np.exp(raw[:, 4])
        return phys

    # ------------------------------------------------------------------
    # Internal: normalization
    # ------------------------------------------------------------------

    def _normalize(self, params: Dict[str, float]) -> np.ndarray:
        """Convert physical params dict → normalized [0, 1]^5 vector."""
        wall_parameter = params["friction"]
        raw = np.array([
            params["rho"],
            np.log(max(params["mu"], 1e-9)) if self._mu_log_scale else params["mu"],
            params["yield_stress"],
            params["flow_index"],
            np.log(max(wall_parameter, 1e-12))
            if self._fr_log_scale
            else wall_parameter,
        ], dtype=np.float64)
        return (raw - self._lo) / self._span

    def _denormalize_single(self, norm: np.ndarray) -> Dict[str, float]:
        """Normalized [0,1]^5 → physical units dict."""
        raw = norm * self._span + self._lo
        return {
            "rho": float(raw[0]),
            "mu": float(np.exp(raw[1]) if self._mu_log_scale else raw[1]),
            "yield_stress": float(raw[2]),
            "flow_index": float(raw[3]),
            "friction": float(np.exp(raw[4]) if self._fr_log_scale else raw[4]),
        }

    def _denormalize_batch(self, norm_batch: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Normalized (N, 5) → tuple of physical arrays (rho, mu, ys, fi, fr)."""
        raw = norm_batch * self._span[np.newaxis, :] + self._lo[np.newaxis, :]
        rho = raw[:, 0].astype(np.float32)
        mu_raw = np.exp(raw[:, 1]) if self._mu_log_scale else raw[:, 1]
        mu = mu_raw.astype(np.float32)
        ys = raw[:, 2].astype(np.float32)
        fi = raw[:, 3].astype(np.float32)
        fr_raw = np.exp(raw[:, 4]) if self._fr_log_scale else raw[:, 4]
        fr = fr_raw.astype(np.float32)
        return rho, mu, ys, fi, fr

    # ------------------------------------------------------------------
    # Internal: uniform sampling
    # ------------------------------------------------------------------

    def _uniform_sample(self, n: int) -> Tuple[np.ndarray, ...]:
        """Uniform sample in physical units."""
        norm = self._uniform_sample_norm(n)
        return self._denormalize_batch(norm)

    def _uniform_sample_norm(self, n: int) -> np.ndarray:
        """Uniform sample in normalized [0, 1]^5 space. Returns (n, 5)."""
        return np.random.uniform(0.0, 1.0, size=(n, 5))

    # ------------------------------------------------------------------
    # Internal: GMM fitting and sampling
    # ------------------------------------------------------------------

    def _update_gmm(self) -> None:
        """Refit the GMM to high-error samples in the buffer.

        Improvements over vanilla GMM fitting:
        1. **Covariance regularization** (``gmm_reg_covar``) prevents
           covariance collapse.
        2. **Time decay** (``buffer_decay_halflife``) down-weights old
           samples so the GMM tracks the *current* policy's weaknesses.
        3. **Weight smoothing** (``gmm_weight_smoothing``) and
           **weight capping** (``max_component_weight``) prevent any
           single component from dominating the mixture.
        """
        if len(self._buffer) < self.cfg.min_samples_for_gmm:
            return

        # Extract buffer data
        all_params = np.array([entry[0] for entry in self._buffer])
        all_errors = np.array([entry[1] for entry in self._buffer])

        # Compute statistics
        self._last_mean_error = float(all_errors.mean())
        high_mask = all_errors >= self.cfg.error_threshold
        n_high = int(high_mask.sum())
        self._last_high_error_frac = n_high / len(all_errors) if len(all_errors) > 0 else 0.0

        if n_high < max(self.cfg.n_components, 3):
            # Not enough high-error samples to fit GMM
            self._gmm_fitted = False
            self._last_gmm_n_components = 0
            return

        # Select high-error samples
        high_params = all_params[high_mask]
        high_errors = all_errors[high_mask]

        # --- Time-decay weighting ---
        # Older samples (lower buffer index) get exponentially lower weight,
        # preventing the GMM from being locked to stale history once the
        # buffer is full.
        halflife = getattr(self.cfg, "buffer_decay_halflife", 0)
        if halflife > 0:
            high_indices = np.where(high_mask)[0]
            buf_len = len(self._buffer)
            age = buf_len - 1 - high_indices          # newest → age 0
            decay = np.exp(-np.log(2.0) * age / halflife)
            sample_weights = high_errors * decay
        else:
            sample_weights = high_errors.copy()

        sample_weights = sample_weights / sample_weights.sum()

        # Determine number of components (don't exceed sample count)
        n_components = min(self.cfg.n_components, n_high // 2, 15)  # 上限从 10 提升到 15
        n_components = max(n_components, 1)

        try:
            from sklearn.mixture import GaussianMixture

            reg_covar = getattr(self.cfg, "gmm_reg_covar", 1e-3)

            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type='full',
                max_iter=100,
                n_init=2,
                reg_covar=reg_covar,              # covariance regularization
                random_state=None,
            )

            # Weighted fitting: repeat samples proportional to weight
            # sklearn GMM doesn't directly support sample weights in all
            # versions, so we use an over-sampling approach.
            repeat_counts = np.maximum(
                1, (sample_weights * len(high_params) * 5).astype(int)
            )
            oversampled = np.repeat(high_params, repeat_counts, axis=0)

            # Add small noise to avoid degenerate covariances
            oversampled = oversampled + np.random.normal(0, 1e-4, oversampled.shape)

            gmm.fit(oversampled)

            # --- Weight smoothing: blend toward uniform ---
            smoothing = getattr(self.cfg, "gmm_weight_smoothing", 0.0)
            if smoothing > 0 and n_components > 1:
                uniform_w = np.ones(n_components) / n_components
                gmm.weights_ = (1.0 - smoothing) * gmm.weights_ + smoothing * uniform_w

            # --- Weight capping: prevent single-component dominance ---
            max_w = getattr(self.cfg, "max_component_weight", 1.0)
            if max_w < 1.0 and n_components > 1:
                gmm.weights_ = np.minimum(gmm.weights_, max_w)
                gmm.weights_ /= gmm.weights_.sum()  # renormalize

            self._gmm = gmm
            self._gmm_fitted = True
            self._last_gmm_n_components = n_components

        except Exception as e:
            print(f"[AdaptiveSampler] GMM fitting failed: {e}")
            self._gmm_fitted = False
            self._last_gmm_n_components = 0

    def _gmm_sample_norm(self, n: int) -> np.ndarray:
        """Sample from the fitted GMM in normalized [0,1]^5 space.

        After drawing from the GMM, an isotropic Gaussian noise of
        ``min_sampling_std`` is added to guarantee a minimum spread even
        when the GMM has collapsed.  Results are clamped to [0, 1].
        """
        if self._gmm is None:
            return self._uniform_sample_norm(n)

        samples, _ = self._gmm.sample(n)

        # Minimum diffusion noise — keeps samples spread even if GMM is
        # extremely concentrated.
        min_std = getattr(self.cfg, "min_sampling_std", 0.0)
        if min_std > 0:
            samples = samples + np.random.normal(0.0, min_std, samples.shape)

        # Clamp to valid normalized range
        samples = np.clip(samples, 0.0, 1.0)
        return samples
