"""Which recordings go into the shareable EMG/EOG sample. Read-only; deterministic.

Rules (user decisions 2026-12-21):
  core   1 subject drawn with numpy.random.default_rng(20261221) from the sorted subjects that are not sub03, sub06,
         sub14, sub16 or sub17 and have no subject-level flag; its session 1; reaching/multigrasp/twist x
         realMove/MI; EMG and EOG.
  edge   EOG of sub03_ses2_reaching_MI (vEOG_U valid only for samples 0..33).
  added  sessions 1-2, any subject except sub06: the recording with the most unlabeled intervals among those with
         at least one late_end trial (ties: most late_end trials, then recording id); EMG and EOG. If no recording
         has both, the one with the most unlabeled intervals (reported as a fallback).
  Session 3 is never selected (asserted).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from load_data import REPO_LAYOUT  # noqa: E402

# Source data versions: where each modality's recording folders and the tables live (relative to the repo root).
DATA_VERSIONS = {
    "data-v1": {"modalities": {"emg": "data/cache/emg_2500hz", "eog": "data/cache/eog_2500hz"},
                "tables": REPO_LAYOUT},
}
SEED = 20261221
EXCLUDED_SUBJECTS = {3, 6, 14, 16, 17}
ADDED_EXCLUDED_SUBJECTS = {6}
TASKS = ["reaching", "multigrasp", "twist"]
CONDS = ["realMove", "MI"]
COND_DIR = {"realMove": "ME", "MI": "MI"}
MOD_DIR = {"emg": "EMG", "eog": "EOG"}
EDGE = ("eog", "sub03_ses2_reaching_MI", "eog:vEOG_U:0:34")
# Subject-level flags documented in reports/trial_table_summary.md (emg_note mi_emg_active on all MI recordings of
# sub06). A subject is also treated as flagged if one non-'ok' emg_note covers every recording of one condition.
SUBJECT_LEVEL_NOTES = {"mi_emg_active"}


def version_paths(version: str, root: Path = ROOT) -> dict:
    if version not in DATA_VERSIONS:
        raise SystemExit(f"unknown data version {version!r}; known: {sorted(DATA_VERSIONS)}")
    v = DATA_VERSIONS[version]
    return {"modalities": {m: root / p for m, p in v["modalities"].items()},
            "tables": {n: root / p for n, p in v["tables"].items()}}


def _txt(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def subject_level_flagged(rec: pd.DataFrame) -> dict:
    out = {}
    for s, g in rec.groupby("subject"):
        reasons = []
        notes = g["emg_note"].str.split(";")
        for n in sorted(SUBJECT_LEVEL_NOTES):
            if notes.apply(lambda x: n in x).any():
                reasons.append(f"documented subject-level note {n}")
        for cond, gc in g.groupby("condition"):
            sets = [set(x) - {"ok", ""} for x in gc["emg_note"].str.split(";")]
            common = set.intersection(*sets)
            if common and gc["session"].nunique() == 3:
                reasons.append(f"{sorted(common)} on every {cond} recording")
        if reasons:
            out[int(s)] = reasons
    return out


def select(version: str = "data-v1", root: Path = ROOT, verbose: bool = True) -> pd.DataFrame:
    paths = version_paths(version, root)
    rec = _txt(paths["tables"]["recordings"])
    trials = _txt(paths["tables"]["trials"])
    unl = _txt(paths["tables"]["unlabeled_intervals"])
    rec["subject_i"] = rec["subject"].astype(int)
    rec["session_i"] = rec["session"].astype(int)

    # core
    flagged = subject_level_flagged(rec)
    pool = [int(s) for s in sorted(rec["subject_i"].unique()) if s not in EXCLUDED_SUBJECTS and s not in flagged]
    subj = int(np.random.default_rng(SEED).choice(pool))
    rows = [(m, f"sub{subj:02d}_ses1_{t}_{c}", "core") for t in TASKS for c in CONDS for m in ("emg", "eog")]
    # edge
    rows.append((EDGE[0], EDGE[1], "edge"))
    # added
    cand = rec[rec["session_i"].isin([1, 2]) & ~rec["subject_i"].isin(ADDED_EXCLUDED_SUBJECTS)].set_index("recording_id")
    n_unl = unl.groupby("recording_id").size().reindex(cand.index).fillna(0).astype(int)
    n_late = (trials["late_end"] == "True").groupby(trials["recording_id"]).sum().reindex(cand.index).fillna(0).astype(int)
    c = pd.DataFrame({"n_unlabeled": n_unl, "n_late_end": n_late})
    both = c[(c.n_late_end > 0) & (c.n_unlabeled > 0)]
    fallback = both.empty
    pick_from = c if fallback else both
    pick_from = pick_from.reset_index().sort_values(["n_unlabeled", "n_late_end", "recording_id"],
                                                    ascending=[False, False, True])
    added = pick_from.iloc[0]
    ties = pick_from[pick_from.n_unlabeled == added.n_unlabeled]
    rows += [(m, added.recording_id, "added") for m in ("emg", "eog")]

    df = pd.DataFrame(rows, columns=["modality", "recording_id", "role"])
    meta = rec.set_index("recording_id").loc[df["recording_id"], ["subject_i", "session_i", "task", "condition"]]
    df = pd.concat([df, meta.reset_index(drop=True).rename(columns={"subject_i": "subject", "session_i": "session"})],
                   axis=1)
    # ---- hard checks
    assert (df["session"] != 3).all() and not df["recording_id"].str.contains("_ses3_").any(), "session 3 selected"
    assert not df.duplicated(["modality", "recording_id"]).any(), "duplicate selection"
    assert (df["modality"] == "emg").sum() == 7 and (df["modality"] == "eog").sum() == 8, df
    edge_dmg = rec.set_index("recording_id").loc[EDGE[1], "damaged_channels"]
    assert edge_dmg == EDGE[2], edge_dmg
    df["src_dir"] = [str(paths["modalities"][m] / r[:5] / r) for m, r in zip(df["modality"], df["recording_id"])]
    for d in df["src_dir"]:
        assert (Path(d) / "signal.npy").is_file(), d
    df["rel_dir"] = [f"{MOD_DIR[m]}/{COND_DIR[c]}/{r}" for m, c, r in zip(df["modality"], df["condition"],
                                                                           df["recording_id"])]
    if verbose:
        print(f"subject-level flagged: {flagged}")
        print(f"core pool ({len(pool)}): {pool} -> sub{subj:02d}")
        print(f"added: {added.recording_id} (unlabeled intervals {added.n_unlabeled}, late_end {added.n_late_end})"
              + (" FALLBACK: no recording has both" if fallback else ""))
        if len(ties) > 1:
            print("  tie on unlabeled intervals, broken by late_end count then id:\n"
                  + ties.to_string(index=False))
    df.attrs.update(subject=subj, pool=pool, flagged=flagged, added=added.recording_id, fallback=fallback,
                    ties=ties.recording_id.tolist())
    return df
