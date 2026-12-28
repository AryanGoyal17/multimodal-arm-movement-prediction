"""Configuration loading, strict validation, canonical hashing, and path safety guards."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

# Canonical allowed schema keys (unknown keys are rejected)
_ALLOWED_SCHEMA: dict[str, set[str] | None] = {
    "condition": None,
    "source": {"units", "electrode_map", "marker_schema", "time_origin"},
    "channels": None,
    "filter": {"order", "low_hz", "high_hz", "padtype", "notch"},
    "baseline": {"window_s_relative_to_cue", "min_clean_fraction", "missing"},
    "blink": {"k", "min_width_s", "max_width_s", "min_distance_s", "margin_s"},
    "resample": {"target_hz", "kaiser_beta"},
    "epoch": {"tmin_s", "tmax_s"},
    "qc": {"flat_s", "outlier_k", "review_fraction"},
    "scaling": {"enabled", "training_manifest"},
}

_REQUIRED_TOP_KEYS = set(_ALLOWED_SCHEMA.keys())
_VALID_PADTYPES = {"odd", "even", "constant", None}
_VALID_UNITS = {"uV", "µV", "μV", "mV", "V", None}
_VALID_MISSING_POLICIES = {"flag"}
_VALID_CONDITIONS = {"realMove"}


class ConfigError(ValueError):
    """Raised when the EOG configuration is invalid or unsafe."""


class PathGuardError(ValueError):
    """Raised when an output path overlaps or resides inside a source directory."""


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_positive_number(val: Any, name: str) -> float:
    if not _is_number(val) or float(val) <= 0.0:
        raise ConfigError(f"{name} must be a finite positive number, got {val!r}")
    return float(val)


def _check_nonneg_number(val: Any, name: str) -> float:
    if not _is_number(val) or float(val) < 0.0:
        raise ConfigError(f"{name} must be a finite non-negative number, got {val!r}")
    return float(val)


def validate_config(
    cfg: dict[str, Any],
    *,
    native_hz: float | None = None,
    allow_non_realmove: bool = False,
) -> dict[str, Any]:
    """Validate configuration strictly and return a deep-copied normalized dict.

    Rejects unknown keys, missing required sections, invalid frequencies,
    reversed windows, and disallowed defaults.
    """
    if not isinstance(cfg, dict):
        raise ConfigError(f"Configuration root must be a mapping, got {type(cfg).__name__}")

    unknown_top = set(cfg.keys()) - _REQUIRED_TOP_KEYS
    if unknown_top:
        raise ConfigError(f"Unknown top-level configuration key(s): {sorted(unknown_top)}")

    missing_top = _REQUIRED_TOP_KEYS - set(cfg.keys())
    if missing_top:
        raise ConfigError(f"Missing required top-level configuration key(s): {sorted(missing_top)}")

    out = copy.deepcopy(cfg)

    for section, allowed_sub in _ALLOWED_SCHEMA.items():
        if allowed_sub is None:
            continue
        sec_val = out[section]
        if not isinstance(sec_val, dict):
            raise ConfigError(f"Section '{section}' must be a mapping, got {type(sec_val).__name__}")
        unknown_sub = set(sec_val.keys()) - allowed_sub
        if unknown_sub:
            raise ConfigError(f"Unknown key(s) in '{section}': {sorted(unknown_sub)}")
        missing_sub = allowed_sub - set(sec_val.keys())
        if missing_sub:
            raise ConfigError(f"Missing required key(s) in '{section}': {sorted(missing_sub)}")

    # Condition check
    cond = out["condition"]
    if not isinstance(cond, str) or not cond.strip():
        raise ConfigError(f"condition must be a non-empty string, got {cond!r}")
    if not allow_non_realmove and cond not in _VALID_CONDITIONS:
        raise ConfigError(
            f"Only motor execution condition 'realMove' is permitted by this plan, got {cond!r}"
        )

    # Source metadata checks (nullable until resolved from evidence in P1)
    src = out["source"]
    if src["units"] is not None:
        if not isinstance(src["units"], str) or src["units"] not in _VALID_UNITS:
            raise ConfigError(
                f"source.units must be one of {sorted(u for u in _VALID_UNITS if u)} or null, "
                f"got {src['units']!r}"
            )
    if src["electrode_map"] is not None and not isinstance(src["electrode_map"], dict):
        raise ConfigError("source.electrode_map must be a dict mapping EOG1..EOG4 or null")
    if src["marker_schema"] is not None and not isinstance(src["marker_schema"], (dict, str)):
        raise ConfigError("source.marker_schema must be a dict, string, or null")
    if src["time_origin"] is not None and not isinstance(src["time_origin"], (dict, str, int, float)):
        raise ConfigError("source.time_origin must be scalar/dict or null")

    # Channels
    channels = out["channels"]
    if channels != ["HEOG", "VEOG"]:
        raise ConfigError(f"channels must be exactly ['HEOG', 'VEOG'], got {channels!r}")

    # Filter
    flt = out["filter"]
    order = flt["order"]
    if not isinstance(order, int) or isinstance(order, bool) or order < 1 or order > 12:
        raise ConfigError(f"filter.order must be an integer in [1, 12], got {order!r}")
    low_hz = _check_positive_number(flt["low_hz"], "filter.low_hz")
    high_hz = _check_positive_number(flt["high_hz"], "filter.high_hz")
    if low_hz >= high_hz:
        raise ConfigError(
            f"filter.low_hz ({low_hz}) must be strictly less than filter.high_hz ({high_hz})"
        )
    if flt["padtype"] not in _VALID_PADTYPES:
        raise ConfigError(f"filter.padtype must be one of {sorted(p for p in _VALID_PADTYPES if p)} or null")
    if not isinstance(flt["notch"], bool):
        raise ConfigError(f"filter.notch must be a boolean, got {flt['notch']!r}")
    if flt["notch"]:
        raise ConfigError("filter.notch must be false by default per EOG preprocessing plan")

    # Resample
    rs = out["resample"]
    target_hz = _check_positive_number(rs["target_hz"], "resample.target_hz")
    kaiser_beta = _check_nonneg_number(rs["kaiser_beta"], "resample.kaiser_beta")
    rs["target_hz"] = int(target_hz) if float(target_hz).is_integer() else target_hz
    rs["kaiser_beta"] = kaiser_beta

    # Nyquist check against target_hz and optional native_hz
    nyq_limit = target_hz / 2.0
    if native_hz is not None:
        native_hz_f = _check_positive_number(native_hz, "native_hz")
        nyq_limit = min(native_hz_f, target_hz) / 2.0
    if high_hz >= nyq_limit:
        raise ConfigError(
            f"filter.high_hz ({high_hz}) must be strictly below Nyquist limit ({nyq_limit} Hz)"
        )

    # Baseline
    bl = out["baseline"]
    win = bl["window_s_relative_to_cue"]
    if not isinstance(win, list) or len(win) != 2:
        raise ConfigError(f"baseline.window_s_relative_to_cue must be a 2-element list, got {win!r}")
    b0, b1 = win
    if not (_is_number(b0) and _is_number(b1)):
        raise ConfigError(f"baseline.window_s_relative_to_cue entries must be finite numbers, got {win!r}")
    if float(b0) >= float(b1):
        raise ConfigError(
            f"baseline.window_s_relative_to_cue start ({b0}) must be < end ({b1})"
        )
    if float(b1) > 0.0:
        raise ConfigError(
            f"baseline.window_s_relative_to_cue end ({b1}) must be <= 0.0 (pre-cue rest only)"
        )
    min_clean = _check_positive_number(bl["min_clean_fraction"], "baseline.min_clean_fraction")
    if min_clean > 1.0:
        raise ConfigError(f"baseline.min_clean_fraction must be in (0, 1], got {min_clean}")
    if bl["missing"] not in _VALID_MISSING_POLICIES:
        raise ConfigError(f"baseline.missing must be one of {sorted(_VALID_MISSING_POLICIES)}")

    # Blink detection
    blk = out["blink"]
    _check_positive_number(blk["k"], "blink.k")
    min_w = _check_positive_number(blk["min_width_s"], "blink.min_width_s")
    max_w = _check_positive_number(blk["max_width_s"], "blink.max_width_s")
    if min_w >= max_w:
        raise ConfigError(f"blink.min_width_s ({min_w}) must be < blink.max_width_s ({max_w})")
    _check_nonneg_number(blk["min_distance_s"], "blink.min_distance_s")
    _check_nonneg_number(blk["margin_s"], "blink.margin_s")

    # Epoch
    ep = out["epoch"]
    if not (_is_number(ep["tmin_s"]) and _is_number(ep["tmax_s"])):
        raise ConfigError(f"epoch.tmin_s and epoch.tmax_s must be finite numbers, got {ep!r}")
    if float(ep["tmin_s"]) >= float(ep["tmax_s"]):
        raise ConfigError(f"epoch.tmin_s ({ep['tmin_s']}) must be < epoch.tmax_s ({ep['tmax_s']})")

    # QC
    qc = out["qc"]
    _check_positive_number(qc["flat_s"], "qc.flat_s")
    _check_positive_number(qc["outlier_k"], "qc.outlier_k")
    rf = _check_positive_number(qc["review_fraction"], "qc.review_fraction")
    if rf > 1.0:
        raise ConfigError(f"qc.review_fraction must be in (0, 1], got {rf}")

    # Scaling (disabled by default)
    sc = out["scaling"]
    if not isinstance(sc["enabled"], bool):
        raise ConfigError(f"scaling.enabled must be a boolean, got {sc['enabled']!r}")
    if sc["enabled"] and not sc["training_manifest"]:
        raise ConfigError("scaling.training_manifest must be provided when scaling.enabled is true")
    if sc["training_manifest"] is not None and not isinstance(sc["training_manifest"], str):
        raise ConfigError("scaling.training_manifest must be a string path or null")

    # Normalize float representations consistently for hashing
    flt["low_hz"] = low_hz
    flt["high_hz"] = high_hz
    bl["window_s_relative_to_cue"] = [float(b0), float(b1)]
    bl["min_clean_fraction"] = min_clean
    ep["tmin_s"] = float(ep["tmin_s"])
    ep["tmax_s"] = float(ep["tmax_s"])

    return out


def load_config(
    path: str | os.PathLike[str],
    *,
    native_hz: float | None = None,
    allow_non_realmove: bool = False,
) -> dict[str, Any]:
    """Load YAML configuration from disk and strictly validate it."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return validate_config(raw, native_hz=native_hz, allow_non_realmove=allow_non_realmove)


def canonical_config_json(cfg: dict[str, Any]) -> str:
    """Serialize a validated configuration deterministically."""
    validated = validate_config(cfg)
    return json.dumps(validated, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(cfg: dict[str, Any]) -> str:
    """Return SHA-256 hex digest of the canonical validated configuration."""
    payload = canonical_config_json(cfg).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_real(path: str | os.PathLike[str]) -> Path:
    """Resolve symlinks strictly for existing parents as well as leaf symlinks."""
    p = Path(path).expanduser()
    try:
        return p.resolve(strict=False)
    except OSError:
        return Path(os.path.realpath(os.fspath(p)))


def guard_output_path(
    output_path: str | os.PathLike[str],
    source_paths: str | os.PathLike[str] | list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...],
) -> Path:
    """Ensure output_path is not equal to or inside any source path (resolving symlinks)."""
    out_real = _resolve_real(output_path)
    if isinstance(source_paths, (str, os.PathLike)):
        src_list = [source_paths]
    else:
        src_list = list(source_paths)

    for src in src_list:
        if src is None:
            continue
        src_real = _resolve_real(src)
        if out_real == src_real:
            raise PathGuardError(
                f"Output path '{out_real}' must not equal source directory '{src_real}'"
            )
        try:
            out_real.relative_to(src_real)
        except ValueError:
            continue
        raise PathGuardError(
            f"Output path '{out_real}' must not reside inside source directory '{src_real}'"
        )
    return out_real
