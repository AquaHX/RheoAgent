# Copyright (c) 2024-2025, RheoAgent Project
# SPDX-License-Identifier: BSD-3-Clause
"""CLI helpers for --no_physics_obs (train / play / eval).

Semantics:
  - (omit flag)              → use all 5 physics params in obs
  - --no_physics_obs         → disable entire physics block (same as ``all``)
  - --no_physics_obs all     → same
  - --no_physics_obs mu rho  → exclude only mu and rho; keep the rest (order preserved)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

# Must match env _physics_param_names order when concatenating obs.
PHYSICS_OBS_KEYS: Tuple[str, ...] = (
    "rho",
    "mu",
    "yield_stress",
    "flow_index",
    "friction",
)
PHYSICS_OBS_ALIASES = {"slip_length": "friction"}
_ALL = "all"


def parse_no_physics_obs_arg(
    values: Optional[Sequence[str]],
) -> Tuple[bool, List[str]]:
    """Parse ``--no_physics_obs`` argv values.

    Args:
        values: From argparse ``nargs='*'``: ``None`` if flag omitted, ``[]`` if bare flag,
            or e.g. ``["mu","rho"]`` / ``["all"]``.

    Returns:
        (include_physics_obs, exclude_list)
        - include_physics_obs False → obs has no physics block (all 5 dropped).
        - include_physics_obs True and exclude_list empty → all 5 included.
        - include_physics_obs True and exclude_list non-empty → drop listed keys only.
    """
    if values is None:
        return True, []

    # Normalize: legacy single-string would be wrapped by caller if needed
    if isinstance(values, str):
        values = [values]

    vals = [v.strip() for v in values if v and str(v).strip()]
    if len(vals) == 0:
        return False, []

    if _ALL in vals:
        if len(vals) > 1:
            raise ValueError(
                f"'{_ALL}' cannot be combined with other names. "
                "Use '--no_physics_obs all' or '--no_physics_obs' alone."
            )
        return False, []

    seen = set()
    exclude: List[str] = []
    for v in vals:
        v = PHYSICS_OBS_ALIASES.get(v, v)
        if v not in PHYSICS_OBS_KEYS:
            raise ValueError(
                f"Unknown physics obs key {v!r}. "
                f"Choose from: {', '.join(PHYSICS_OBS_KEYS)} or 'slip_length', "
                f"or '{_ALL}'."
            )
        if v not in seen:
            seen.add(v)
            exclude.append(v)

    if len(exclude) >= 5:
        return False, []

    return True, exclude


def attach_no_physics_to_args(args, *, force: bool = False) -> None:
    """Populate args.npo_include_physics and args.npo_exclude once."""
    if getattr(args, "_npo_attached", False) and not force:
        return
    raw = getattr(args, "no_physics_obs", None)
    inc, excl = parse_no_physics_arg_compat(raw)
    args.npo_include_physics = inc
    args.npo_exclude = excl
    args._npo_attached = True


def parse_no_physics_arg_compat(raw) -> Tuple[bool, List[str]]:
    """Accept list from argparse or legacy single str."""
    if raw is None:
        return parse_no_physics_obs_arg(None)
    if isinstance(raw, str):
        return parse_no_physics_obs_arg([raw])
    return parse_no_physics_obs_arg(raw)


def physics_dim_from_exclude(exclude: Sequence[str]) -> int:
    """Expected physics MLP input dim = 5 - |exclude| (each key once)."""
    keys = {
        PHYSICS_OBS_ALIASES.get(name, name)
        for name in exclude
    } & set(PHYSICS_OBS_KEYS)
    return 5 - len(keys)


def format_no_physics_status(include_physics: bool, exclude: Sequence[str]) -> str:
    if not include_physics:
        return "完全禁用"
    if not exclude:
        return "启用 (全部5参数)"
    excluded = {
        PHYSICS_OBS_ALIASES.get(name, name)
        for name in exclude
    }
    wall_excluded = "friction" in excluded
    kept = [k for k in PHYSICS_OBS_KEYS[:4] if k not in excluded]
    if not wall_excluded:
        kept.append("wall_parameter")
    return f"启用 (仅保留 {', '.join(kept)}；已排除 {', '.join(exclude)})"


def tag_fragment_no_physics(include_physics: bool, exclude: Sequence[str]) -> str:
    """Short string for run tags / filenames."""
    if not include_physics:
        return "noobs-all"
    if not exclude:
        return ""
    return "noobs-excl_" + "_".join(exclude)


def select_included_physics_from_full5(
    full5: "torch.Tensor",
    exclude: Sequence[str],
) -> "torch.Tensor":
    """Drop columns matching ``exclude`` from canonical (N,5) tensor.

    Deprecated for current obs layout (physics tail is now always 5-dim with
    excluded columns zeroed). Kept for back-compat with older callers.
    Prefer :func:`zero_excluded_in_full5`.
    """
    import torch

    ex = {PHYSICS_OBS_ALIASES.get(name, name) for name in exclude}
    cols = [i for i, k in enumerate(PHYSICS_OBS_KEYS) if k not in ex]
    if not cols:
        return full5[:, :0]
    idx = torch.tensor(cols, dtype=torch.long, device=full5.device)
    return full5.index_select(1, idx)


def zero_excluded_in_full5(
    full5: "torch.Tensor",
    exclude: Sequence[str],
) -> "torch.Tensor":
    """Return a copy of (N,5) tensor with ``exclude`` columns set to 0.

    Matches the env-side convention: physics observation is always 5-dim, and
    excluded params are zeroed in normalized space (0 == DR-range midpoint).
    """
    import torch

    out = full5.clone()
    if not exclude:
        return out
    ex = {PHYSICS_OBS_ALIASES.get(name, name) for name in exclude}
    cols = [i for i, k in enumerate(PHYSICS_OBS_KEYS) if k in ex]
    if cols:
        idx = torch.tensor(cols, dtype=torch.long, device=out.device)
        out.index_fill_(1, idx, 0.0)
    return out


def friction_column_in_full5(exclude: Sequence[str]) -> Optional[int]:
    """Column index of friction in the canonical 5-dim physics tail.

    Returns ``4`` when friction is not excluded, ``None`` otherwise.
    """
    ex = {PHYSICS_OBS_ALIASES.get(name, name) for name in exclude}
    if "friction" in ex:
        return None
    return PHYSICS_OBS_KEYS.index("friction")


def friction_column_in_reduced_physics_tail(exclude: Sequence[str]) -> Optional[int]:
    """Index within the *reduced* physics tail where friction lives, or None if dropped.

    Deprecated for current obs layout. Use :func:`friction_column_in_full5`.
    """
    ex = {PHYSICS_OBS_ALIASES.get(name, name) for name in exclude}
    included = [k for k in PHYSICS_OBS_KEYS if k not in ex]
    if "friction" not in included:
        return None
    return included.index("friction")
