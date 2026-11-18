"""采样工具：支持 Uniform / LHS / Sobol 采样策略"""

import copy
import numpy as np
from typing import Tuple, Literal

try:
    from scipy.stats import qmc
    HAS_SCIPY_QMC = True
except ImportError:
    HAS_SCIPY_QMC = False
    print("[Warning] scipy.stats.qmc not available, falling back to uniform sampling")


class PhysicsSampler:
    """物理参数采样器，支持多种采样策略"""

    def __init__(
        self,
        strategy: Literal["uniform", "lhs", "sobol"] = "lhs",
        seed: int = None,
    ):
        """
        Args:
            strategy: 采样策略
                - "uniform": 纯随机均匀采样（默认旧方案）
                - "lhs": Latin Hypercube Sampling（推荐，覆盖更均匀）
                - "sobol": Sobol 低差异序列（最均匀，但需样本数为 2^k）
            seed: 随机种子
        """
        self.strategy = strategy if HAS_SCIPY_QMC else "uniform"
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._sampler = None

        if self.strategy != "uniform" and not HAS_SCIPY_QMC:
            print(f"[Warning] scipy.stats.qmc not available, falling back to uniform")
            self.strategy = "uniform"

        if self.strategy == "lhs":
            self._sampler = qmc.LatinHypercube(d=5, seed=self._rng)
        elif self.strategy == "sobol":
            self._sampler = qmc.Sobol(d=5, scramble=True, seed=self._rng)

    def state_dict(self) -> dict:
        """Return enough state to continue every sampling strategy exactly."""
        return {
            "strategy": self.strategy,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "sampler": copy.deepcopy(self._sampler),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a state produced by :meth:`state_dict`."""
        if state.get("strategy") != self.strategy:
            raise ValueError(
                "PhysicsSampler strategy mismatch: "
                f"checkpoint={state.get('strategy')!r}, current={self.strategy!r}"
            )
        self._rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self._sampler = copy.deepcopy(state.get("sampler"))

    def sample(
        self,
        n_samples: int,
        rho_range: Tuple[float, float],
        mu_range: Tuple[float, float],
        mu_log_scale: bool,
        yield_stress_range: Tuple[float, float],
        flow_index_range: Tuple[float, float],
        friction_range: Tuple[float, float],
        friction_log_scale: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """采样一批物理参数

        Returns:
            (rho, mu, yield_stress, flow_index, friction)，每个都是 (n_samples,) 的 float32
        """
        if friction_log_scale and friction_range[0] <= 0.0:
            raise ValueError(
                f"Log-scale wall-parameter range must be positive: {friction_range}"
            )
        if self.strategy == "uniform":
            return self._sample_uniform(
                n_samples, rho_range, mu_range, mu_log_scale,
                yield_stress_range, flow_index_range, friction_range,
                friction_log_scale,
            )
        elif self.strategy == "lhs":
            return self._sample_lhs(
                n_samples, rho_range, mu_range, mu_log_scale,
                yield_stress_range, flow_index_range, friction_range,
                friction_log_scale,
            )
        elif self.strategy == "sobol":
            return self._sample_sobol(
                n_samples, rho_range, mu_range, mu_log_scale,
                yield_stress_range, flow_index_range, friction_range,
                friction_log_scale,
            )
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _sample_uniform(self, n_samples, rho_range, mu_range, mu_log_scale,
                        yield_stress_range, flow_index_range, friction_range,
                        friction_log_scale=False):
        """纯随机均匀采样（原始方案）"""
        rho = self._rng.uniform(*rho_range, size=n_samples).astype(np.float32)

        if mu_log_scale:
            log_mu = self._rng.uniform(np.log(mu_range[0]), np.log(mu_range[1]), size=n_samples)
            mu = np.exp(log_mu).astype(np.float32)
        else:
            mu = self._rng.uniform(*mu_range, size=n_samples).astype(np.float32)

        ys = self._rng.uniform(*yield_stress_range, size=n_samples).astype(np.float32)
        fi = self._rng.uniform(*flow_index_range, size=n_samples).astype(np.float32)
        if friction_log_scale:
            fr = np.exp(self._rng.uniform(np.log(friction_range[0]), np.log(friction_range[1]), size=n_samples))
        else:
            fr = self._rng.uniform(*friction_range, size=n_samples)
        fr = fr.astype(np.float32)

        return rho, mu, ys, fi, fr

    def _sample_lhs(self, n_samples, rho_range, mu_range, mu_log_scale,
                    yield_stress_range, flow_index_range, friction_range,
                    friction_log_scale=False):
        """Latin Hypercube Sampling - 保证每个维度分层均匀覆盖

        优点：
        - 每个维度分成 n_samples 个区间，每个区间恰好采样一次
        - 避免随机聚集和空洞
        - 边界和角落覆盖更好
        """
        # 生成 [0, 1]^5 的样本
        samples = self._sampler.random(n=n_samples)

        # 映射到实际范围
        rho = self._map_to_range(samples[:, 0], rho_range)

        if mu_log_scale:
            log_mu_min, log_mu_max = np.log(mu_range[0]), np.log(mu_range[1])
            log_mu = self._map_to_range(samples[:, 1], (log_mu_min, log_mu_max))
            mu = np.exp(log_mu)
        else:
            mu = self._map_to_range(samples[:, 1], mu_range)

        ys = self._map_to_range(samples[:, 2], yield_stress_range)
        fi = self._map_to_range(samples[:, 3], flow_index_range)
        fr_range = (np.log(friction_range[0]), np.log(friction_range[1])) if friction_log_scale else friction_range
        fr = self._map_to_range(samples[:, 4], fr_range)
        if friction_log_scale:
            fr = np.exp(fr)

        return rho.astype(np.float32), mu.astype(np.float32), ys.astype(np.float32), fi.astype(np.float32), fr.astype(np.float32)

    def _sample_sobol(self, n_samples, rho_range, mu_range, mu_log_scale,
                      yield_stress_range, flow_index_range, friction_range,
                      friction_log_scale=False):
        """Sobol 低差异序列 - 最均匀的覆盖

        优点：
        - 理论上最优的低差异分布
        - 适合需要非常均匀探索的场景

        注意：
        - 最好 n_samples 是 2 的幂次（64, 128, 256...），否则效果打折扣
        """
        samples = self._sampler.random(n=n_samples)

        # 映射逻辑同 LHS
        rho = self._map_to_range(samples[:, 0], rho_range)

        if mu_log_scale:
            log_mu_min, log_mu_max = np.log(mu_range[0]), np.log(mu_range[1])
            log_mu = self._map_to_range(samples[:, 1], (log_mu_min, log_mu_max))
            mu = np.exp(log_mu)
        else:
            mu = self._map_to_range(samples[:, 1], mu_range)

        ys = self._map_to_range(samples[:, 2], yield_stress_range)
        fi = self._map_to_range(samples[:, 3], flow_index_range)
        fr_range = (np.log(friction_range[0]), np.log(friction_range[1])) if friction_log_scale else friction_range
        fr = self._map_to_range(samples[:, 4], fr_range)
        if friction_log_scale:
            fr = np.exp(fr)

        return rho.astype(np.float32), mu.astype(np.float32), ys.astype(np.float32), fi.astype(np.float32), fr.astype(np.float32)

    @staticmethod
    def _map_to_range(samples_01: np.ndarray, range_tuple: Tuple[float, float]) -> np.ndarray:
        """将 [0, 1] 的样本映射到指定范围"""
        low, high = range_tuple
        return samples_01 * (high - low) + low


# 便捷函数
def sample_physics_parameters(
    n_samples: int,
    rho_range: Tuple[float, float],
    mu_range: Tuple[float, float],
    mu_log_scale: bool,
    yield_stress_range: Tuple[float, float],
    flow_index_range: Tuple[float, float],
    friction_range: Tuple[float, float],
    strategy: Literal["uniform", "lhs", "sobol"] = "lhs",
    seed: int = None,
    friction_log_scale: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """一次性采样物理参数（无状态版本）

    Args:
        n_samples: 采样数量
        rho_range: 密度范围 (kg/m³)
        mu_range: 黏度范围 (Pa·s)
        mu_log_scale: 黏度是否用对数尺度
        yield_stress_range: 屈服应力范围 (Pa)
        flow_index_range: 流动指数范围 (无量纲)
        friction_range: 摩擦系数范围
        strategy: 采样策略 ("uniform" | "lhs" | "sobol")
        seed: 随机种子

    Returns:
        (rho, mu, yield_stress, flow_index, friction)
    """
    sampler = PhysicsSampler(strategy=strategy, seed=seed)
    return sampler.sample(
        n_samples, rho_range, mu_range, mu_log_scale,
        yield_stress_range, flow_index_range, friction_range,
        friction_log_scale=friction_log_scale,
    )
