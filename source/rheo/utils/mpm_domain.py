"""MPM domain geometry with configurable world bounds and isotropic cells."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple


DomainPoint = Tuple[float, float, float]
GridResolution = Tuple[int, int, int]


@dataclass(frozen=True)
class MPMDomain:
    domain_min: DomainPoint
    domain_max: DomainPoint
    cell_size: float
    block_size: int = 8

    def __post_init__(self):
        lower = tuple(float(value) for value in self.domain_min)
        upper = tuple(float(value) for value in self.domain_max)
        if len(lower) != 3 or len(upper) != 3:
            raise ValueError("MPM domain bounds must each contain three values")
        if any(not math.isfinite(value) for value in lower + upper):
            raise ValueError("MPM domain bounds must be finite")
        if any(maximum <= minimum for minimum, maximum in zip(lower, upper)):
            raise ValueError("mpm_domain_max must exceed mpm_domain_min on every axis")
        if not math.isfinite(self.cell_size) or self.cell_size <= 0.0:
            raise ValueError("mpm_grid_cell_size must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        object.__setattr__(self, "domain_min", lower)
        object.__setattr__(self, "domain_max", upper)
        object.__setattr__(self, "cell_size", float(self.cell_size))

    @property
    def requested_size(self) -> DomainPoint:
        return tuple(maximum - minimum for minimum, maximum in zip(self.domain_min, self.domain_max))

    @property
    def dx(self) -> float:
        return self.cell_size

    @property
    def grid_resolution(self) -> GridResolution:
        return tuple(
            self.block_size * math.ceil(size / self.cell_size / self.block_size)
            for size in self.requested_size
        )

    @property
    def allocated_size(self) -> DomainPoint:
        return tuple(cells * self.cell_size for cells in self.grid_resolution)

    @property
    def allocated_max(self) -> DomainPoint:
        return tuple(minimum + size for minimum, size in zip(self.domain_min, self.allocated_size))

    @property
    def block_resolution(self) -> GridResolution:
        return tuple(cells // self.block_size for cells in self.grid_resolution)

    def contains(self, point: Sequence[float], margin: float = 0.0) -> bool:
        if len(point) != 3:
            return False
        return all(
            minimum + margin <= float(value) <= maximum - margin
            for value, minimum, maximum in zip(point, self.domain_min, self.domain_max)
        )

    def fit_unit_box_bounds(self, lower: Sequence[float], upper: Sequence[float]):
        if len(lower) != 3 or len(upper) != 3:
            raise ValueError("cube boundary lower/upper must have three values")
        fitted_lower = tuple(minimum + float(margin) for minimum, margin in zip(self.domain_min, lower))
        fitted_upper = tuple(maximum - (1.0 - float(value)) for maximum, value in zip(self.domain_max, upper))
        if any(lo < minimum or hi > maximum or hi <= lo for lo, hi, minimum, maximum in zip(
            fitted_lower, fitted_upper, self.domain_min, self.domain_max
        )):
            raise ValueError("MPM domain is too small for the configured cube boundary margins")
        return fitted_lower, fitted_upper
