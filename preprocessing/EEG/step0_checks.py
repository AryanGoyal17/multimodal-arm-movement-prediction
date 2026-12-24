"""Step 0 checks for EEG preprocessing v1 -> <paths.reports>/step0_checks.md and step0_checks.json.

    .\\.venv\\Scripts\\python.exe -I -u preprocessing\\EEG\\step0_checks.py

a  decimation code of the EEG cache: quoted lines, look-ahead measured on the coefficients, edge behaviour
b  channel names, FCz as reference (files, raw header, data), what the files say about the EOG reference
c  seconds from recording start to the first word cue (action cue - 3 s), all 450 recordings, from the tables
d  free disk space; estimated output size for all 450 recordings (float32, 61 channels)
e  tools/load_data.py on an EEG recording; the EEG loader against a direct np.load + scale
Only session 1-2 signals are opened (session guard installed); session-3 rows of the tables are read in c and d.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_io  # noqa: E402
import filters  # noqa: E402
import spikes  # noqa: E402
import to_250hz  # noqa: E402
import bad_channels as bcm  # noqa: E402
import load_data  # noqa: E402

ROOT = eeg_io.ROOT
VHDR = ROOT / "data" / "docs" / "Scripts" / "Sample_Data" / "SampleData_ERSP.vhdr"
PAPER = ("Jeong et al. 2020, GigaScience 9(10) giaa098 (PMC7539536), section 'EEG signals': \"Ground and reference "
         "channels were placed on the Fpz and FCz, respectively (see Fig. 4).\" Section 'EMG signals': \"The ground "
         "and reference were recorded in Fpz and FCz, respectively, which are the same as the EEG and EOG signals.\" "
         "Section 'EOG signals': the FT9, FT10, TP9 and TP10 electrodes \"were moved to the region around the eyes "
         "to function as EOG channels.\"")
QUOTE_PATTERNS = [r"^NUMTAPS = ", r"^F_PASS, F_STOP = ", r"^REMEZ_WEIGHT = ", r"^PADTYPE = ",
                  r"h = ss\.remez\(", r"fs=FS_ORIG, maxiter=200\)", r"return h / h\.sum\(\)",
                  r"y = ss\.resample_poly\(x\.ravel\(\)\.astype\(np\.float64\) \* res\[c\], 1, DECIM, window=h"]


def check_a() -> dict:
    src = (ROOT / "tools" / "convert_eeg.py").read_text(encoding="utf-8").splitlines()
    quotes = []
    for pat in QUOTE_PATTERNS:
        hits = [(i + 1, line.strip()) for i, line in enumerate(src) if re.search(pat, line)]
        if not hits:
            raise SystemExit(f"step 0a: pattern {pat!r} not found in tools/convert_eeg.py")
        quotes.append(hits[0])
    # dependence of each output sample on the input, measured on the actual function
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.standard_normal(n)
    y0 = to_250hz.to_250hz(x)
    k = 1000
    dep = []
    for off in (-221, -220, 220, 221):
        x2 = x.copy()
        x2[10 * k + off] += 1.0
        dep.append((off, bool(to_250hz.to_250hz(x2)[k] != y0[k])))
    x3 = x.copy()
    x3[-1] += 1.0
    first_changed = np.nonzero(to_250hz.to_250hz(x3) != y0)[0]
    imp = np.zeros(n)
    imp[10 * 777] = 1.0
    yi = to_250hz.to_250hz(imp)
    return {"quotes": quotes, "numtaps": int(to_250hz.H.size), "symmetric": bool(np.array_equal(to_250hz.H, to_250hz.H[::-1])),
            "h_sha256": to_250hz.H_SHA256, "half": to_250hz.HALF, "lookahead_ms": to_250hz.LOOKAHEAD_MS,
            "dependence": dep, "impulse_at_10m_peaks_at_m": bool(int(np.argmax(yi)) == 777),
            "last_sample_changes_outputs": [int(first_changed.min()), int(first_changed.max()),
                                            int(first_changed.size)]}


def check_b(cfg: dict) -> dict:
    ch = list(cfg["input"]["eeg_channels"])
    txt = VHDR.read_text(encoding="utf-8")
    chan_lines = re.findall(r"^Ch(\d+)=([^,]*),([^,]*),([^,]*),(.*)$", txt, flags=re.M)
    ref_fields = sorted({r[2] for r in chan_lines})
    eog_lines = [f"Ch{r[0]}={r[1]},{r[2]},{r[3]},{r[4]}" for r in chan_lines if "EOG" in r[1]]
    imp = re.findall(r"^(Gnd|Ref):\s+(\d+)\s*$", txt, flags=re.M)
    names_in_header = [r[1] for r in chan_lines]
    # data: amplitude vs angular distance to FCz (one session-1 recording per pilot subject)
    sos = filters.highpass_sos(cfg, cfg["input"]["fs_eeg"])
    settle = filters.settling_samples(sos, cfg["input"]["fs_eeg"], cfg["highpass"]["settling_tolerance"],
                                      cfg["highpass"]["settling_search_s"])
    win = spikes.window_length(cfg, cfg["input"]["fs_eeg"])
    pos = eeg_io.read_mnt_pos3d(cfg, f"sub{cfg['run']['subjects'][0]:02d}_ses1_reaching_realMove").T
    ref = bcm.bbci_position(cfg["reference"]["bbci_angles_deg"])
    ang = bcm.angles_deg(pos, ref[None, :])[:, 0]
    amp = {}
    for s in cfg["run"]["subjects"]:
        rid = f"sub{s:02d}_ses1_reaching_realMove"
        rec = eeg_io.load_eeg(cfg, rid)
        x = filters.causal_filter(rec.signal, sos)
        del rec
        _, sd = spikes.window_stats(x, win, cfg["spikes"]["ptp_floor_uv"])
        use = spikes.usable_windows(x.shape[0], win, settle, None)
        del x
        msd = np.median(sd[use], axis=0)
        order = np.argsort(msd)
        rho = pd.Series(msd).rank().corr(pd.Series(ang).rank())
        amp[rid] = {"smallest4": [(ch[i], round(float(msd[i]), 2), round(float(ang[i]), 1)) for i in order[:4]],
                    "largest2": [(ch[i], round(float(msd[i]), 1)) for i in order[-2:]],
                    "spearman_amplitude_vs_angle_to_FCz": round(float(rho), 3)}
    # EOG files
    eog_rid = f"sub{cfg['run']['subjects'][0]:02d}_ses1_reaching_realMove"
    einfo = json.loads((eeg_io.eog_dir(cfg, eog_rid) / "info.json").read_text(encoding="utf-8"))
    with np.load(eeg_io.eog_dir(cfg, eog_rid) / "meta.npz", allow_pickle=False) as z:
        schema = json.loads(str(z["__schema__"]))
        mnt = dict(zip(schema["variables"]["mnt"]["fields"], schema["variables"]["mnt"]["el"][0]))
        nfo_fields = schema["variables"]["nfo"]["fields"]
        eog_pos_nan = bool(np.isnan(z[mnt["pos_3d"]["key"]]).all())
    e = load_data.load_recording(eeg_io.eog_dir(cfg, eog_rid))
    e250 = to_250hz.to_250hz(e.signal)
    del e
    hp = np.column_stack([filters.causal_filter(e250[:, c], sos) for c in range(4)])[settle:]
    r_ud = float(np.corrcoef(hp[:, 2], hp[:, 3])[0, 1])
    r_lr = float(np.corrcoef(hp[:, 0], hp[:, 1])[0, 1])
    return {"channels": ch, "n": len(ch), "fcz_in_channels": "FCz" in ch, "fpz_in_channels": "Fpz" in ch,
            "header_channels": len(chan_lines), "header_reference_fields": ref_fields,
            "header_fcz_listed": "FCz" in names_in_header, "header_ref_gnd_impedance": imp,
            "header_eog_lines": eog_lines, "paper": PAPER, "amplitude": amp,
            "eog_clab": einfo["signal"]["clab"], "eog_nfo_fields": nfo_fields, "eog_mnt_pos_all_nan": eog_pos_nan,
            "eog_r_vU_vD": round(r_ud, 3), "eog_r_hL_hR": round(r_lr, 3), "eog_rid": eog_rid}


def check_c(cfg: dict, tables: dict, settle_s: float) -> dict:
    tr = tables["trials"]
    first = tr.groupby("recording_id")["cue_sample_250"].min() / cfg["input"]["fs_eeg"] - 3.0
    if len(first) != 450:
        raise SystemExit(f"step 0c: {len(first)} recordings with trials, expected 450")
    under5 = first[first < 5.0].sort_values()
    under_settle = first[first < settle_s].sort_values()
    prep_start = tr["cue_sample_250"] / cfg["input"]["fs_eeg"] - 3.0
    return {"n": int(len(first)), "min_s": float(first.min()), "min_recording": str(first.idxmin()),
            "median_s": float(first.median()), "max_s": float(first.max()),
            "under_5s": {k: round(float(v), 3) for k, v in under5.items()},
            "under_settling": {k: round(float(v), 3) for k, v in under_settle.items()},
            "trials_with_prep_start_before_settling": int((prep_start < settle_s).sum()), "settling_s": settle_s}


def check_d(cfg: dict) -> dict:
    ix = pd.read_csv(eeg_io.rpath(cfg, "eeg_cache") / "index.csv", dtype=str, keep_default_na=False)
    n = ix["n_samples_cache"].astype(np.int64)
    win = spikes.window_length(cfg, cfg["input"]["fs_eeg"])
    eeg_b = int(n.sum()) * 61 * 4
    nw = (-(-n // win)).sum()
    aux_b = int(nw) * 60 * (1 + 4)                                  # spike mask (bool) + log-ptp (float32)
    free = {d: shutil.disk_usage(d).free for d in ("D:/", "C:/")}
    return {"n_recordings": int(len(ix)), "total_samples_250": int(n.sum()), "eeg_bytes": eeg_b,
            "aux_bytes": aux_b, "total_bytes": eeg_b + aux_b, "free_bytes": free}


def check_e(cfg: dict) -> dict:
    rid = f"sub{cfg['run']['subjects'][0]:02d}_ses1_twist_MI"
    d = eeg_io.eeg_dir(cfg, rid)
    try:
        load_data.load_recording(d)
        ld = "loaded (unexpected)"
    except load_data.LoadError as ex:
        ld = f"LoadError: {ex}"
    rec = eeg_io.load_eeg(cfg, rid)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    direct = np.load(d / "signal.npy").astype(np.float64) * np.asarray(info["signal"]["scale_per_channel"])
    return {"rid": rid, "load_data_on_eeg": ld, "shape": list(rec.signal.shape), "dtype": str(rec.signal.dtype),
            "max_abs_diff_vs_direct": float(np.max(np.abs(rec.signal - direct))),
            "identical": bool(np.array_equal(rec.signal, direct))}


def main() -> int:
    cfg = eeg_io.load_config()
    eeg_io.install_session_guard(cfg)
    tables = load_data.load_tables(eeg_io.rpath(cfg, "tables_root"))
    fs = cfg["input"]["fs_eeg"]
    sos = filters.highpass_sos(cfg, fs)
    settle = filters.settling_samples(sos, fs, cfg["highpass"]["settling_tolerance"], cfg["highpass"]["settling_search_s"])
    a = check_a()
    b = check_b(cfg)
    c = check_c(cfg, tables, settle / fs)
    d = check_d(cfg)
    e = check_e(cfg)
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    res = {"a": a, "b": b, "c": c, "d": d, "e": e, "gitignore_data_rule": [g for g in gi if g.strip() == "data/"],
           "settling_samples": settle}
    out = eeg_io.rpath(cfg, "reports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "step0_checks.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    ok_a = a["numtaps"] == 441 and a["symmetric"] and a["dependence"] == [(-221, False), (-220, True), (220, True), (221, False)]
    ok_b = (not b["fcz_in_channels"]) and b["n"] == 60
    ok_c = c["n"] == 450
    gb = 1e9
    L = ["# Step 0 checks (EEG preprocessing v1)", "",
         f"Generated by `preprocessing/EEG/step0_checks.py`. Pass: a {ok_a}, b {ok_b}, c {ok_c}.", "",
         "## a. Decimation code of the 250 Hz EEG cache (`tools/convert_eeg.py`)", ""]
    L += [f"- line {ln}: `{q}`" for ln, q in a["quotes"]]
    L += ["", f"Confirmed: {a['numtaps']}-tap symmetric FIR (sha256 `{a['h_sha256'][:16]}...`), applied with "
          f"`resample_poly(x, 1, 10, window=h, padtype='line')`. Cache sample k = original sample 10k (impulse at 10m "
          f"peaks at m: {a['impulse_at_10m_peaks_at_m']}). "
          f"Output k depends on input 10k-220 ... 10k+220 (measured: offsets {a['dependence']}), so the look-ahead "
          f"is {a['half']} samples = {a['lookahead_ms']:.0f} ms at 2500 Hz.",
          f"Correction/addition: padtype='line' extends the edges along the straight line through the first and the "
          f"last sample of the whole recording, so a change of the LAST input sample changes output samples "
          f"{a['last_sample_changes_outputs'][0]}-{a['last_sample_changes_outputs'][1]} "
          f"({a['last_sample_changes_outputs'][2]} samples: the first and the last 22, i.e. 88 ms at each end).", "",
          "## b. Reference", "",
          f"60 channels: {', '.join(b['channels'])}.", "",
          f"- FCz in the 60 channels: {b['fcz_in_channels']} (Fpz: {b['fpz_in_channels']}). The raw BrainVision header "
          f"(`data/docs/Scripts/Sample_Data/SampleData_ERSP.vhdr`) lists {b['header_channels']} channels, FCz not among "
          f"them ({b['header_fcz_listed']}); the reference-channel field is {b['header_reference_fields']} (empty = the "
          f"amplifier's common reference) for every channel; its impedance table has separate entries "
          f"{b['header_ref_gnd_impedance']} for the reference and ground electrodes, which are not recorded channels. "
          f"The header does not name their sites.",
          f"- Paper: {b['paper']}",
          "- Data: with FCz as the reference, channels next to FCz should be the smallest. Median 1 s window SD after "
          "the 0.1 Hz high-pass (channel, uV, angle to FCz in degrees):"]
    for rid, v in b["amplitude"].items():
        L.append(f"  - {rid}: smallest {v['smallest4']}; largest {v['largest2']}; Spearman(amplitude, angle to FCz) "
                 f"= {v['spearman_amplitude_vs_angle_to_FCz']}")
    L += [f"- EOG reference: the EOG files ({b['eog_clab']}) carry no reference information (nfo fields "
          f"{b['eog_nfo_fields']}; mnt positions all NaN: {b['eog_mnt_pos_all_nan']}). The raw header gives "
          f"{'; '.join(b['header_eog_lines'])}: empty reference field, i.e. each EOG channel is recorded against the "
          f"same common reference (FCz) as the EEG, not as a bipolar pair; the paper says the same. The two vertical "
          f"channels are anti-correlated (r(vEOG_U, vEOG_D) = {b['eog_r_vU_vD']}, {b['eog_rid']}), as expected for "
          f"monopolar electrodes above and below the eye; the bipolar H and V are therefore formed here.", "",
          "## c. Recording start to the first word cue (action cue - 3 s), all 450 recordings (trials.csv)", "",
          f"min {c['min_s']:.3f} s ({c['min_recording']}), median {c['median_s']:.3f} s, max {c['max_s']:.3f} s. "
          f"Under 5 s: {c['under_5s']}.",
          f"For reference, the high-pass settling time is {c['settling_s']:.3f} s; recordings whose first word cue is "
          f"earlier: {c['under_settling']}; trials (all 450 recordings) whose preparation period starts inside it: "
          f"{c['trials_with_prep_start_before_settling']}.", "",
          "## d. Disk", "",
          f"Free: D: {d['free_bytes']['D:/'] / gb:.1f} GB, C: {d['free_bytes']['C:/'] / gb:.1f} GB. All 450 recordings: "
          f"{d['total_samples_250']:,} samples at 250 Hz -> EEG float32 x 61 channels = {d['eeg_bytes'] / gb:.2f} GB "
          f"(+ spike mask and log-ptp {d['aux_bytes'] / gb:.3f} GB) = {d['total_bytes'] / gb:.2f} GB.",
          f"Output path `data/processed/eeg_v1/` is git-ignored by the rule {res['gitignore_data_rule']} in `.gitignore` "
          f"(no git command was run).", "",
          "## e. Loader", "",
          f"`tools/load_data.load_recording` on an EEG recording ({e['rid']}): {e['load_data_on_eeg']}",
          f"So EEG is read by `preprocessing/EEG/eeg_io.load_eeg`: shape {e['shape']}, {e['dtype']}; against a direct "
          f"`np.load(signal.npy) * scale_per_channel`: max |diff| = {e['max_abs_diff_vs_direct']}, identical "
          f"{e['identical']}.", ""]
    (out / "step0_checks.md").write_text("\n".join(L), encoding="utf-8")
    print(f"step 0: a {ok_a}  b {ok_b}  c {ok_c}  (see {out / 'step0_checks.md'})")
    return 0 if (ok_a and ok_b and ok_c) else 1


if __name__ == "__main__":
    sys.exit(main())
