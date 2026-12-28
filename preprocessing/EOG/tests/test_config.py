"""P0.1 tests: configuration validation, canonical hashing, and symlink-aware path guards."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from exo_eog.config import (
    ConfigError,
    PathGuardError,
    config_hash,
    guard_output_path,
    load_config,
    validate_config,
)

DEFAULT_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "eog.yaml"


def _load_default() -> dict:
    return load_config(DEFAULT_CFG_PATH)


def test_default_config_loads_and_hashes_stably():
    c1 = _load_default()
    c2 = _load_default()
    assert c1["condition"] == "realMove"
    assert c1["channels"] == ["HEOG", "VEOG"]
    assert c1["filter"]["order"] == 4
    assert c1["filter"]["low_hz"] == 0.1
    assert c1["filter"]["high_hz"] == 30.0
    assert c1["filter"]["notch"] is False
    assert c1["scaling"]["enabled"] is False
    assert config_hash(c1) == config_hash(c2)


def test_changing_cutoff_changes_hash():
    c1 = _load_default()
    c2 = copy.deepcopy(c1)
    c2["filter"]["high_hz"] = 25.0
    assert config_hash(c1) != config_hash(c2)


def test_unknown_keys_rejected():
    cfg = _load_default()
    cfg["unexpected_key"] = 123
    with pytest.raises(ConfigError, match="Unknown top-level"):
        validate_config(cfg)

    cfg2 = _load_default()
    cfg2["filter"]["unknown_sub"] = 1
    with pytest.raises(ConfigError, match="Unknown key"):
        validate_config(cfg2)


def test_invalid_cutoffs_rejected():
    cfg = _load_default()
    cfg["filter"]["low_hz"] = 35.0
    cfg["filter"]["high_hz"] = 30.0
    with pytest.raises(ConfigError, match="strictly less than"):
        validate_config(cfg)

    cfg2 = _load_default()
    cfg2["filter"]["high_hz"] = 125.0  # equals Nyquist for 250 Hz target
    with pytest.raises(ConfigError, match="Nyquist"):
        validate_config(cfg2)

    cfg3 = _load_default()
    cfg3["filter"]["low_hz"] = 0.0
    with pytest.raises(ConfigError, match="positive number"):
        validate_config(cfg3)


def test_reversed_windows_rejected():
    cfg = _load_default()
    cfg["baseline"]["window_s_relative_to_cue"] = [0.0, -1.0]
    with pytest.raises(ConfigError, match="< end"):
        validate_config(cfg)

    cfg2 = _load_default()
    cfg2["baseline"]["window_s_relative_to_cue"] = [-1.0, 0.5]
    with pytest.raises(ConfigError, match="<= 0.0"):
        validate_config(cfg2)

    cfg3 = _load_default()
    cfg3["epoch"]["tmin_s"] = 4.0
    cfg3["epoch"]["tmax_s"] = 0.0
    with pytest.raises(ConfigError, match="tmin_s"):
        validate_config(cfg3)

    cfg4 = _load_default()
    cfg4["blink"]["min_width_s"] = 0.8
    cfg4["blink"]["max_width_s"] = 0.6
    with pytest.raises(ConfigError, match="min_width_s"):
        validate_config(cfg4)


def test_imagery_condition_rejected_by_default():
    cfg = _load_default()
    cfg["condition"] = "motorImagery"
    with pytest.raises(ConfigError, match="realMove"):
        validate_config(cfg)


def test_scaling_enabled_requires_manifest():
    cfg = _load_default()
    cfg["scaling"]["enabled"] = True
    cfg["scaling"]["training_manifest"] = None
    with pytest.raises(ConfigError, match="training_manifest"):
        validate_config(cfg)


def test_path_guard_blocks_inside_source_and_symlink_alias(tmp_path: Path):
    source = tmp_path / "raw_cache"
    source.mkdir()
    alias = tmp_path / "cache_symlink"
    alias.symlink_to(source)
    outside = tmp_path / "outputs"
    outside.mkdir()

    # Inside real source
    with pytest.raises(PathGuardError):
        guard_output_path(source / "run_001", source)
    # Equal to source
    with pytest.raises(PathGuardError):
        guard_output_path(source, source)
    # Through symlink alias
    with pytest.raises(PathGuardError):
        guard_output_path(alias / "run_001", source)
    with pytest.raises(PathGuardError):
        guard_output_path(source / "run_001", alias)
    # Valid outside path
    resolved = guard_output_path(outside / "run_001", source)
    assert resolved == (outside / "run_001").resolve()


def test_yaml_roundtrip_unknown_key(tmp_path: Path):
    bad = _load_default()
    bad["qc"]["extra"] = True
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown key"):
        load_config(p)
