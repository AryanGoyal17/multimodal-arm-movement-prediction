"""Figures for EEG preprocessing v1 (sessions 1-2 only) -> <paths.reports>/fig_*.png and figures.json.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\make_figures.py

fig_example_20s.png      one 20 s stretch with blinks: cache, after step 2, after step 5, after eye removal
fig_psd.png              Welch power spectra of the same four stages, one recording per pilot subject
fig_blink_average.png    average blink at Fp1/Fp2 before and after eye removal (all session 1-2 recordings)
Needs the outputs of run_pipeline.py (saved EEG and subject settings). Eye removal uses the subject's pooled weights.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402
import eye  # noqa: E402
import filters  # noqa: E402
import pipeline  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]       # validated categorical slots (light surface)
BEFORE, AFTER = "#9a9a9a", "#257de0"
STAGES = ["cache (FCz ref.)", "after high-pass (step 2)", "after repair + average ref. (step 5)",
          "after eye removal (not saved)"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def stages(ctx, cfg, rid):
    """Four stages of one recording, float64 (T, ...), plus H, V, availability, settings."""
    subj = eeg_io.parse_rid(rid)[0]
    st = pipeline.load_settings(cfg, subj)
    raw = eeg_io.load_eeg(cfg, rid).signal
    hp = filters.causal_filter(raw, ctx.sos)
    s5 = np.load(eeg_io.rpath(cfg, "output") / rid[:5] / rid / "eeg.npy").astype(np.float64)
    H, V, avail, _ = eye.eye_signals(cfg, rid, s5.shape[0], ctx.sos, ctx.settle)
    clean, _ = eye.apply_eye_removal(s5, H, V, st.eye_weights)
    return raw, hp, s5, clean, H, V, avail, st


def blink_peaks(cfg, ctx, V, ok):
    f = cfg["figures"]
    Vf = np.where(np.isfinite(V), V, 0.0)
    pk, _ = ss.find_peaks(Vf, prominence=f["blink_prominence_uv"], distance=int(f["blink_min_distance_s"] * ctx.fs))
    return pk[ok[pk]]


def fig_example(ctx, cfg, out):
    f = cfg["figures"]
    rid = f["example_recording"]
    raw, hp, s5, clean, H, V, avail, st = stages(ctx, cfg, rid)
    T = s5.shape[0]
    k0, k1 = ctx.kept(rid)
    n = int(f["example_window_s"] * ctx.fs)
    ok = np.zeros(T, dtype=bool)
    ok[max(k0, ctx.settle):k1] = True
    ok &= avail
    pk = blink_peaks(cfg, ctx, V, ok)
    start = None
    for s in range(max(k0, ctx.settle), k1 - n, int(f["example_step_s"] * ctx.fs)):
        if ((pk >= s) & (pk < s + n)).sum() >= f["example_min_blinks"] and ok[s:s + n].all():
            start = s
            break
    if start is None:
        raise SystemExit("no 20 s window with enough blinks")
    sl = slice(start, start + n)
    t = np.arange(n) / ctx.fs
    chans = f["example_channels"]
    i60 = [ctx.channels60.index(c) for c in chans]
    i61 = [ctx.channels61.index(c) for c in chans]
    data = [raw[sl][:, i60] - raw[sl][:, i60].mean(axis=0), hp[sl][:, i60], s5[sl][:, i61], clean[sl][:, i61]]
    off = f["example_offset_uv"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 6.2), sharey=True)
    bl = pk[(pk >= start) & (pk < start + n)] - start
    for ax, d, title in zip(axes, data, STAGES):
        for b in bl:
            ax.axvspan(b / ctx.fs - 0.15, b / ctx.fs + 0.25, color=GRID, lw=0)
        for j, c in enumerate(chans):
            ax.plot(t, d[:, j] - j * off, color=INK, lw=0.7)
        ax.plot(t, V[sl] / 4 - (len(chans) + 0.6) * off, color=SERIES[0], lw=0.9)
        ax.plot(t, H[sl] / 4 - (len(chans) + 1.6) * off, color=SERIES[0], lw=0.9, alpha=0.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("time (s)")
        ax.set_xlim(0, t[-1])
    axes[0].set_yticks([-j * off for j in range(len(chans))] + [-(len(chans) + 0.6) * off, -(len(chans) + 1.6) * off])
    axes[0].set_yticklabels(chans + ["V/4 (EOG)", "H/4 (EOG)"])
    top = 1.9 * off
    axes[-1].plot([t[-1] - 0.3, t[-1] - 0.3], [top, top - 100], color=INK, lw=1.5, clip_on=False)
    axes[-1].text(t[-1] - 0.6, top - 50, "100 µV", va="center", ha="right", color=INK)
    axes[0].set_ylim(-(len(chans) + 2.4) * off, top + 0.2 * off)
    fig.suptitle(f"{rid}, {start / ctx.fs:.0f}-{(start + n) / ctx.fs:.0f} s: grey bands = blinks (V peaks); "
                 f"cache panel: 20 s mean removed for display", x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_example_20s.png", dpi=f["dpi"])
    plt.close(fig)
    return {"recording": rid, "start_s": start / ctx.fs, "n_blinks_in_window": int(bl.size)}


def fig_psd(ctx, cfg, out):
    f = cfg["figures"]
    groups = f["psd_groups"]
    subs = cfg["run"]["subjects"]
    fig, axes = plt.subplots(len(subs), len(groups), figsize=(10, 3.0 * len(subs)), sharex=True)
    nseg = int(f["psd_segment_s"] * ctx.fs)
    res = {}
    for r, s in enumerate(subs):
        rid = f"sub{s:02d}_{f['psd_recording']}"
        raw, hp, s5, clean, H, V, avail, st = stages(ctx, cfg, rid)
        k0, k1 = ctx.kept(rid)
        a0 = max(k0, ctx.settle)
        if not avail[a0:k1].all():
            raise SystemExit(f"{rid}: EOG missing inside the PSD span")
        res[rid] = {}
        for c, (gname, chans) in enumerate(groups.items()):
            ax = axes[r, c]
            i60 = [ctx.channels60.index(x) for x in chans]
            i61 = [ctx.channels61.index(x) for x in chans]
            curves = [raw[a0:k1][:, i60], hp[a0:k1][:, i60], s5[a0:k1][:, i61], clean[a0:k1][:, i61]]
            ps = []
            for d, col, lab in zip(curves, SERIES, STAGES):
                fr, P = ss.welch(d, fs=ctx.fs, nperseg=nseg, noverlap=nseg // 2, axis=0)
                P = P.mean(axis=1)
                m = (fr >= f["psd_fmin_hz"]) & (fr <= f["psd_fmax_hz"])
                ax.loglog(fr[m], P[m], color=col, lw=1.4, label=lab)
                ps.append((fr, P))
            fr = ps[0][0]
            band = {"below_3hz": (fr > 0) & (fr < 3), "8_30hz": (fr >= 8) & (fr <= 30)}
            res[rid][gname] = {b: {"step5_over_cache": float(ps[2][1][m].sum() / ps[0][1][m].sum()),
                                   "eye_removed_over_step5": float(ps[3][1][m].sum() / ps[2][1][m].sum())}
                               for b, m in band.items()}
            ax.axvspan(42, f["psd_fmax_hz"], color=GRID, lw=0)
            ax.set_title(f"{rid}: {gname} ({', '.join(chans)})", loc="left")
            ax.grid(True, which="major", color=GRID, lw=0.6)
            if c == 0:
                ax.set_ylabel("power (µV²/Hz)")
            if r == len(subs) - 1:
                ax.set_xlabel("frequency (Hz)")
            if r == 0 and c == 0:
                ax.legend(loc="lower left")
            if r == 0 and c == 1:
                ax.text(0.99, 0.97, "grey band: above the authors'\n~45 Hz low-pass", transform=ax.transAxes,
                        ha="right", va="top", color=INK2, fontsize=7)
    fig.suptitle("Power spectra (Welch, 4 s Hann, KEPT segment after settling)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_psd.png", dpi=f["dpi"])
    plt.close(fig)
    return res


def fig_blink(ctx, cfg, out):
    f = cfg["figures"]
    subs = cfg["run"]["subjects"]
    e0, e1 = (int(round(x * ctx.fs)) for x in f["blink_epoch_s"])
    chans = f["blink_channels"]
    fig, axes = plt.subplots(1 + len(chans), len(subs), figsize=(4.0 * len(subs), 2.3 * (1 + len(chans))),
                             sharex=True, gridspec_kw={"height_ratios": [0.7] + [1] * len(chans)})
    tt = np.arange(e0, e1) / ctx.fs
    res = {}
    for col, s in enumerate(subs):
        st = pipeline.load_settings(cfg, s)
        ic = [ctx.channels61.index(c) for c in chans]
        sums = {"V": np.zeros(e1 - e0), "before": np.zeros((e1 - e0, len(ic))), "after": np.zeros((e1 - e0, len(ic)))}
        nb = 0
        for rid in ctx.subject_rids(s, cfg["run"]["sessions"]):
            d = eeg_io.rpath(cfg, "output") / rid[:5] / rid
            s5 = np.load(d / "eeg.npy", mmap_mode="r")
            T = s5.shape[0]
            H, V, avail, _ = eye.eye_signals(cfg, rid, T, ctx.sos, ctx.settle)
            mask = np.load(d / "spike_mask.npy")
            k0, k1 = ctx.kept(rid)
            ok = np.zeros(T, dtype=bool)
            ok[max(k0, ctx.settle):k1] = True
            ok &= avail & np.repeat(~mask[:, st.good].any(axis=1), ctx.win)[:T]
            pk = blink_peaks(cfg, ctx, V, ok)
            pk = pk[(pk + e0 >= 0) & (pk + e1 <= T)]
            pk = pk[[bool(ok[p + e0:p + e1].all()) for p in pk]]
            for p in pk:
                seg = np.asarray(s5[p + e0:p + e1][:, ic], dtype=np.float64)
                h, v = H[p + e0:p + e1], V[p + e0:p + e1]
                sums["V"] += v
                sums["before"] += seg
                sums["after"] += seg - h[:, None] * st.eye_weights[1, ic] - v[:, None] * st.eye_weights[2, ic]
            nb += pk.size
        avg = {k: v / max(nb, 1) for k, v in sums.items()}
        z = tt == 0
        res[f"sub{s:02d}"] = {"n_blinks": nb, "V_peak_uv": float(avg["V"][z][0]),
                              **{f"{c}_at_peak_before_uv": float(avg["before"][z][0][j]) for j, c in enumerate(chans)},
                              **{f"{c}_at_peak_after_uv": float(avg["after"][z][0][j]) for j, c in enumerate(chans)}}
        ax = axes[0, col]
        ax.plot(tt, avg["V"], color=SERIES[0], lw=1.6)
        ax.set_title(f"sub{s:02d}: V (EOG), {nb} blinks", loc="left")
        ax.grid(True, color=GRID, lw=0.6)
        for j, c in enumerate(chans):
            ax = axes[1 + j, col]
            ax.plot(tt, avg["before"][:, j], color=BEFORE, lw=1.6)
            ax.plot(tt, avg["after"][:, j], color=AFTER, lw=1.6)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_title(f"{c} (average reference)", loc="left")
            ib = int(np.argmax(np.abs(avg["before"][:, j])))
            ax.annotate("before", (tt[ib], avg["before"][ib, j]), xytext=(6, 0), textcoords="offset points",
                        color=INK, fontsize=7.5, va="center")
            ax.annotate("after eye removal", (tt[-1], avg["after"][-1, j]), xytext=(-4, 8), textcoords="offset points",
                        color=INK, fontsize=7.5, ha="right")
            if col == 0:
                ax.set_ylabel("µV")
        axes[-1, col].set_xlabel("time from V peak (s)")
    axes[0, 0].set_ylabel("µV")
    fig.suptitle("Average blink, sessions 1-2 (blinks in usable, spike-free stretches; pooled subject weights)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_blink_average.png", dpi=f["dpi"])
    plt.close(fig)
    return res


def main() -> int:
    cfg = eeg_io.load_config()
    eeg_io.install_session_guard(cfg)
    ctx = pipeline.Context(cfg)
    for s in cfg["run"]["subjects"]:
        if any(eeg_io.parse_rid(r)[1] not in (1, 2) for r in ctx.subject_rids(s, cfg["run"]["sessions"])):
            raise SystemExit("figures use sessions 1-2 only")
    out = eeg_io.rpath(cfg, "reports")
    res = {"example": fig_example(ctx, cfg, out)}
    print("example done", flush=True)
    res["psd"] = fig_psd(ctx, cfg, out)
    print("psd done", flush=True)
    res["blink"] = fig_blink(ctx, cfg, out)
    (out / "figures.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
