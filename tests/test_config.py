"""Unit tests for MAHLV configuration loader and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mahlv.core.config import (
    MAHLVConfig,
    ThresholdsConfig,
    WeightsConfig,
    load_config,
)


def test_load_default_yaml_config() -> None:
    default_path = Path(__file__).resolve().parent.parent / "config" / "mahlv_default.yaml"
    cfg = load_config(default_path)

    assert cfg.weights.as_tuple() == (0.2, 0.2, 0.2, 0.2, 0.2)
    assert cfg.kinematics.v_max == 30.0
    assert cfg.kinematics.R_c == 150.0
    assert cfg.kinematics.rho == 0.8
    assert cfg.windows.n_min == 5
    assert cfg.thresholds.N == 100
    assert cfg.thresholds.N_0 == 20
    assert cfg.thresholds.tau_floor == 0.35
    assert cfg.thresholds.lambda_ratio == 0.5
    assert cfg.rsu_coordinates["rsu1"] == (0.0, 0.0)
    assert cfg.rsu_coordinates["rsu4"] == (750.0, 0.0)


def test_load_json_config(tmp_path: Path) -> None:
    payload = {
        "weights": {"w1": 0.25, "w2": 0.15, "w3": 0.25, "w4": 0.15, "w5": 0.20},
        "thresholds": {"N": 50, "N_0": 10, "k": 2.0, "tau_floor": 0.4, "lambda_ratio": 0.5},
        "rsu_coordinates": {"rsuA": [10, 20], "rsuB": [110, 20]},
    }
    cfg_file = tmp_path / "mahlv.json"
    cfg_file.write_text(json.dumps(payload), encoding="utf-8")

    cfg = load_config(cfg_file)
    assert cfg.weights.w1 == 0.25
    assert cfg.thresholds.N == 50
    assert cfg.rsu_coordinates["rsuA"] == (10.0, 20.0)


def test_missing_config_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("nonexistent_config.yaml")


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        MAHLVConfig(weights=WeightsConfig(w1=0.3, w2=0.2, w3=0.2, w4=0.2, w5=0.2))


def test_negative_weight_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        MAHLVConfig(weights=WeightsConfig(w1=-0.1, w2=0.3, w3=0.3, w4=0.3, w5=0.2))


def test_proposition_1_violation_raises() -> None:
    # max(w_k) == tau_floor must fail
    with pytest.raises(ValueError, match="Proposition 1"):
        MAHLVConfig(
            weights=WeightsConfig(w1=0.4, w2=0.15, w3=0.15, w4=0.15, w5=0.15),
            thresholds=ThresholdsConfig(tau_floor=0.4),
        )


def test_invalid_threshold_bounds_raise() -> None:
    with pytest.raises(ValueError, match="N_0"):
        MAHLVConfig(thresholds=ThresholdsConfig(N=10, N_0=15))

    with pytest.raises(ValueError, match="lambda_ratio"):
        MAHLVConfig(thresholds=ThresholdsConfig(lambda_ratio=1.0))


def test_invalid_rsu_coordinates_raise(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad_rsu.yaml"
    cfg_file.write_text("rsu_coordinates:\n  rsu1: [1.0, 2.0, 3.0]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2-element"):
        load_config(cfg_file)
