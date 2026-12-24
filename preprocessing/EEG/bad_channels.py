"""Step 4: bad channels (one fixed list per subject from the settings recordings) and spherical-spline repair.

Rules, evaluated per recording on the high-passed signal (FCz reference), usable windows only:
  flat        median window SD < flat_sd_uv                                  (almost no signal)
  amplitude   median window SD / median over neighbours > amp_ratio_high, or < amp_ratio_low; the low side is
              not applied to channels within near_reference_max_angle_deg of FCz (small because FCz is the reference)
  correlation max |r| with any neighbour < corr_min; r on the corr_band signal, pooled over usable windows that are
              not spike-flagged in either channel of the pair
  spikes      fraction of usable windows spike-flagged (limit k) > spike_window_fraction
A channel is bad when it fails any rule in more than fail_fraction of the subject's settings recordings.

Positions: mnt.pos_3d of the source files (BBCI montage on the unit sphere); FCz, which is not in the files, is added
with the same BBCI formula (config reference.bbci_angles_deg). Repair: spherical splines (Perrin et al. 1989) from
the good channels plus FCz (identically 0 before re-referencing) to the bad channels, as one fixed 60 x 60 matrix R
applied as x_repaired = x @ R.T (identity rows for good channels; the FCz column drops out because FCz is 0).
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import legval

RULES = ("flat", "amplitude", "correlation", "spikes")


# ------------------------------------------------------------------------------------------------ geometry
def bbci_position(angles_deg) -> np.ndarray:
    a, b = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    return np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])


def angles_deg(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    pn = p / np.linalg.norm(p, axis=-1, keepdims=True)
    qn = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.rad2deg(np.arccos(np.clip(pn @ qn.T, -1.0, 1.0)))


class Geometry:
    def __init__(self, cfg: dict, pos60: np.ndarray):
        """pos60: (60, 3) unit-sphere positions in channel order."""
        if not np.allclose(np.linalg.norm(pos60, axis=1), 1.0, rtol=0, atol=1e-12):
            raise ValueError("electrode positions are not on the unit sphere")
        bc = cfg["bad_channels"]
        self.pos = pos60
        self.ref_pos = bbci_position(cfg["reference"]["bbci_angles_deg"])
        ang = angles_deg(pos60, pos60)
        np.fill_diagonal(ang, np.inf)
        self.neigh = ang <= bc["neighbour_max_angle_deg"]
        if self.neigh.sum(axis=1).min() < 2:
            raise ValueError("a channel has fewer than 2 neighbours")
        self.ref_angle = angles_deg(pos60, self.ref_pos[None, :])[:, 0]
        self.near_ref = self.ref_angle <= bc["near_reference_max_angle_deg"]
        if np.min(np.linalg.norm(pos60 - self.ref_pos, axis=1)) < 1e-6:
            raise ValueError("the reference position coincides with a recorded channel")
        i, j = np.nonzero(np.triu(self.neigh, 1))
        self.pairs = np.stack([i, j], axis=1)            # neighbour pairs i < j


# ------------------------------------------------------------------------------------------------ per recording
def window_pair_sums(xb: np.ndarray, win: int, pairs: np.ndarray, chunk: int = 256):
    """Per full window: sums S1 (nw, C), S2 (nw, C) and pair cross-products P (nw, n_pairs) of xb (T, C)."""
    T, C = xb.shape
    nf = T // win
    S1 = np.empty((nf, C))
    S2 = np.empty((nf, C))
    P = np.empty((nf, pairs.shape[0]))
    for w0 in range(0, nf, chunk):
        w1 = min(nf, w0 + chunk)
        blk = xb[w0 * win: w1 * win].reshape(w1 - w0, win, C)
        S1[w0:w1] = blk.sum(axis=1)
        S2[w0:w1] = (blk * blk).sum(axis=1)
        P[w0:w1] = np.einsum("wti,wti->wi", blk[:, :, pairs[:, 0]], blk[:, :, pairs[:, 1]])
    return S1, S2, P


def recording_failures(cfg: dict, geo: Geometry, sd: np.ndarray, usable: np.ndarray, flagged: np.ndarray,
                       S1: np.ndarray, S2: np.ndarray, P: np.ndarray, win: int) -> dict:
    """Rule results of one recording. sd/flagged: (n_windows, 60); usable: (n_windows,); S1/S2/P: full windows."""
    bc = cfg["bad_channels"]
    nf = S1.shape[0]
    use = usable.copy()
    if use[nf:].any():
        raise ValueError("a partial window is marked usable")
    use = use[:nf]
    n_use = int(use.sum())
    if n_use * win < bc["min_usable_s"] * cfg["input"]["fs_eeg"]:
        raise ValueError(f"only {n_use} usable windows")
    msd = np.median(sd[:nf][use], axis=0)
    C = msd.size
    neigh_med = np.array([np.median(msd[geo.neigh[c]]) for c in range(C)])
    ratio = msd / neigh_med
    flat = msd < bc["flat_sd_uv"]
    amp = (ratio > bc["amp_ratio_high"]) | ((ratio < bc["amp_ratio_low"]) & ~geo.near_ref)
    # neighbour correlations from window sums, excluding windows flagged in either channel of the pair
    fl = flagged[:nf]
    r = np.zeros((C, C))
    for p, (i, j) in enumerate(geo.pairs):
        m = use & ~fl[:, i] & ~fl[:, j]
        n = m.sum() * win
        if n < bc["min_usable_s"] * cfg["input"]["fs_eeg"]:
            raise ValueError(f"too few clean windows for the pair {i},{j}")
        si, sj = S1[m, i].sum(), S1[m, j].sum()
        vi = S2[m, i].sum() - si * si / n
        vj = S2[m, j].sum() - sj * sj / n
        cij = P[m, p].sum() - si * sj / n
        r[i, j] = r[j, i] = cij / np.sqrt(vi * vj) if vi > 0 and vj > 0 else 0.0
    maxr = np.array([np.max(np.abs(r[c, geo.neigh[c]])) for c in range(C)])
    corr = maxr < bc["corr_min"]
    spike_frac = fl[use].mean(axis=0)
    spk = spike_frac > bc["spike_window_fraction"]
    return {"median_sd": msd, "ratio": ratio, "max_neighbour_r": maxr, "spike_fraction": spike_frac,
            "fail": np.stack([flat, amp, corr, spk], axis=1), "n_usable_windows": n_use}


def decide(cfg: dict, fails: np.ndarray, sessions: np.ndarray) -> dict:
    """fails: (n_rec, 60, 4) bool; sessions: (n_rec,). Bad = any rule failed in > fail_fraction of recordings."""
    frac = cfg["bad_channels"]["fail_fraction"]
    any_fail = fails.any(axis=2)                                    # (n_rec, 60)
    n_fail = any_fail.sum(axis=0)
    bad = n_fail > frac * fails.shape[0]
    per_session = {}
    for s in np.unique(sessions):
        m = sessions == s
        per_session[int(s)] = any_fail[m].sum(axis=0) > frac * m.sum()
    sess_fail = np.stack([per_session[s] for s in sorted(per_session)], axis=1)
    one_session = sess_fail.sum(axis=1) == 1
    return {"bad": bad, "n_fail": n_fail, "rule_counts": fails.sum(axis=0), "session_fail": per_session,
            "one_session": one_session}


# ------------------------------------------------------------------------------------------------ spline
def _calc_g(cosang: np.ndarray, stiffness: int, n_terms: int) -> np.ndarray:
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    factors = (2 * n + 1) / (n ** stiffness * (n + 1) ** stiffness * 4 * np.pi)
    return legval(cosang, np.r_[0.0, factors])


def spline_weights(pos_from: np.ndarray, pos_to: np.ndarray, stiffness: int, n_terms: int, alpha: float):
    """(n_to, n_from) spherical-spline interpolation weights (rows sum to 1)."""
    pf = pos_from / np.linalg.norm(pos_from, axis=1, keepdims=True)
    pt = pos_to / np.linalg.norm(pos_to, axis=1, keepdims=True)
    G = _calc_g(np.clip(pf @ pf.T, -1, 1), stiffness, n_terms)
    G.flat[:: G.shape[0] + 1] += alpha
    Gt = _calc_g(np.clip(pt @ pf.T, -1, 1), stiffness, n_terms)
    nf = pf.shape[0]
    Cm = np.block([[G, np.ones((nf, 1))], [np.ones((1, nf)), np.zeros((1, 1))]])
    Ci = np.linalg.pinv(Cm)
    return np.hstack([Gt, np.ones((pt.shape[0], 1))]) @ Ci[:, :-1]


def repair_matrix(cfg: dict, geo: Geometry, bad: np.ndarray):
    """R (60, 60) and the full weights (n_bad, n_good [+1 for FCz])."""
    sp = cfg["spline"]
    C = bad.size
    R = np.eye(C)
    if not bad.any():
        return R, np.zeros((0, int((~bad).sum()) + int(sp["reference_as_source"])))
    good = np.nonzero(~bad)[0]
    src = geo.pos[good]
    if sp["reference_as_source"]:
        src = np.vstack([src, geo.ref_pos])
    W = spline_weights(src, geo.pos[bad], int(sp["stiffness"]), int(sp["n_legendre_terms"]), float(sp["alpha"]))
    for row, b in enumerate(np.nonzero(bad)[0]):
        R[b, :] = 0.0
        R[b, good] = W[row, : good.size]          # FCz column (if any) multiplies 0 and drops out
    return R, W
