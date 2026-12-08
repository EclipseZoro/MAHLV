"""External YAML/JSON configuration loader and validator for MAHLV."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class WeightsConfig:
    """Signal fusion weights w1..w5."""

    w1: float = 0.2
    w2: float = 0.2
    w3: float = 0.2
    w4: float = 0.2
    w5: float = 0.2

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        """Return weights in order (w1, w2, w3, w4, w5)."""
        return (self.w1, self.w2, self.w3, self.w4, self.w5)


@dataclass(frozen=True)
class KinematicsConfig:
    """Physical mobility and RSU coverage parameters."""

    v_max: float = 30.0
    R_c: float = 150.0
    rho: float = 0.8


@dataclass(frozen=True)
class WindowsConfig:
    """Time-window and count parameters for verification signals."""

    T_p: float = 0.05
    delta_a: float = 2.0
    delta_f: float = 2.0
    delta_d: float = 5.0
    delta_r: float = 0.5
    n_min: int = 5


@dataclass(frozen=True)
class ThresholdsConfig:
    """Adaptive threshold manager parameters."""

    N: int = 100
    N_0: int = 20
    k: float = 2.0
    tau_floor: float = 0.4
    lambda_ratio: float = 0.5


@dataclass(frozen=True)
class LoggingConfig:
    """Structured decision logging configuration."""

    decision_log_path: str = "logs/mahlv_decisions.jsonl"


@dataclass(frozen=True)
class MAHLVConfig:
    """Top-level validated configuration for MAHLV."""

    weights: WeightsConfig = field(default_factory=WeightsConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    windows: WindowsConfig = field(default_factory=WindowsConfig)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    rsu_coordinates: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_config(self)


def validate_config(cfg: MAHLVConfig) -> None:
    """Validate all mathematical and operational invariants on MAHLVConfig."""
    w = cfg.weights.as_tuple()
    if any(val < 0.0 for val in w):
        raise ValueError("All signal weights w1..w5 must be non-negative.")
    if not math.isclose(sum(w), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Signal weights must sum to 1.0, got {sum(w):.6f}.")

    # Proposition 1: no single non-zero signal may trigger REJECT alone.
    if max(w) >= cfg.thresholds.tau_floor:
        raise ValueError(
            f"Proposition 1 violated: max(w_k)={max(w)} must be < tau_floor={cfg.thresholds.tau_floor}."
        )

    kin = cfg.kinematics
    if kin.v_max <= 0.0:
        raise ValueError("kinematics.v_max must be > 0.")
    if kin.R_c <= 0.0:
        raise ValueError("kinematics.R_c must be > 0.")
    if not (0.0 <= kin.rho <= 1.0):
        raise ValueError("kinematics.rho must be in [0.0, 1.0].")

    win = cfg.windows
    if win.T_p <= 0.0:
        raise ValueError("windows.T_p must be > 0.")
    if win.delta_a < 0.0 or win.delta_f < 0.0 or win.delta_d < 0.0:
        raise ValueError("windows.delta_a, delta_f, and delta_d must be >= 0.")
    if win.delta_r <= 0.0:
        raise ValueError("windows.delta_r must be > 0.")
    if win.n_min < 0:
        raise ValueError("windows.n_min must be >= 0.")

    th = cfg.thresholds
    if th.N < 1:
        raise ValueError("thresholds.N must be >= 1.")
    if not (1 <= th.N_0 <= th.N):
        raise ValueError("thresholds.N_0 must satisfy 1 <= N_0 <= N.")
    if th.k < 0.0:
        raise ValueError("thresholds.k must be >= 0.")
    if not (0.0 < th.tau_floor <= 1.0):
        raise ValueError("thresholds.tau_floor must be in (0.0, 1.0].")
    if not (0.0 < th.lambda_ratio < 1.0):
        raise ValueError("thresholds.lambda_ratio must be in (0.0, 1.0).")

    for rsu_id, coords in cfg.rsu_coordinates.items():
        if not isinstance(rsu_id, str) or not rsu_id:
            raise ValueError("RSU IDs in rsu_coordinates must be non-empty strings.")
        if len(coords) != 2:
            raise ValueError(f"RSU '{rsu_id}' coordinates must have 2 elements (x, y).")


def _parse_rsu_coordinates(raw: Mapping[str, Any] | None) -> dict[str, tuple[float, float]]:
    if not raw:
        return {}
    parsed: dict[str, tuple[float, float]] = {}
    for rsu_id, coords in raw.items():
        if not isinstance(coords, (list, tuple)) or len(coords) != 2:
            raise ValueError(f"RSU '{rsu_id}' coordinates must be a 2-element list/tuple [x, y].")
        parsed[str(rsu_id)] = (float(coords[0]), float(coords[1]))
    return parsed


def load_config(path: str | Path) -> MAHLVConfig:
    """Load and validate MAHLVConfig from a YAML or JSON file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = yaml.safe_load(raw_text)

    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ValueError("Configuration root must be a mapping/object.")

    weights = WeightsConfig(**data.get("weights", {}))
    kinematics = KinematicsConfig(**data.get("kinematics", {}))
    windows = WindowsConfig(**data.get("windows", {}))
    thresholds = ThresholdsConfig(**data.get("thresholds", {}))
    logging_cfg = LoggingConfig(**data.get("logging", {}))
    rsu_coords = _parse_rsu_coordinates(data.get("rsu_coordinates"))

    return MAHLVConfig(
        weights=weights,
        kinematics=kinematics,
        windows=windows,
        thresholds=thresholds,
        logging=logging_cfg,
        rsu_coordinates=rsu_coords,
    )
