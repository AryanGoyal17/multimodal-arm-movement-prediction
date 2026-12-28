"""Command-line interface for exo_eog matching the Section G command contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exo_eog.config import ConfigError, PathGuardError, config_hash, guard_output_path, load_config
from exo_eog.export import verify_run_independent, write_manifest
from exo_eog.io_eog import discover, write_inventory_csv
from exo_eog.pipeline import process_single_recording, run_batch
from exo_eog.scaling import run_scaling_for_recording
from exo_eog.synthetic import write_synthetic_suite


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="exo_eog", description="EOG preprocessing pipeline (Jeong et al., GigaDB 100788).")
    sub = p.add_subparsers(dest="command", required=True)

    sp_ins = sub.add_parser("inspect", help="Inventory candidate recordings without writing to source tree.")
    sp_ins.add_argument("--source", required=True, help="Source data directory or file.")
    sp_ins.add_argument("--config", required=True, help="Path to YAML configuration.")
    sp_ins.add_argument("--reports-dir", default="reports", help="Directory for inventory.csv.")

    sp_pil = sub.add_parser("pilot", help="Run pilot preprocessing + 300 DPI diagnostic plots on one recording.")
    sp_pil.add_argument("--source", required=True, help="Source data directory or recording file.")
    sp_pil.add_argument("--recording", required=True, help="Recording ID or path.")
    sp_pil.add_argument("--config", required=True, help="Path to YAML configuration.")
    sp_pil.add_argument("--out", default="outputs/pilot_run", help="Output run directory (outside source).")
    sp_pil.add_argument("--figures-dir", default="reports/figures", help="Output directory for 300 DPI figures.")
    sp_pil.add_argument("--trial-root", default=None, help="Optional directory containing EEG trial tables.")
    sp_pil.add_argument("--overwrite", action="store_true")

    sp_run = sub.add_parser("run", help="Run frozen pipeline across all eligible realMove recordings.")
    sp_run.add_argument("--source", required=True, help="Source data directory.")
    sp_run.add_argument("--condition", default="realMove", help="Condition filter (only realMove permitted).")
    sp_run.add_argument("--config", required=True, help="Path to YAML configuration.")
    sp_run.add_argument("--out", default="outputs/batch_run", help="Output run directory (outside source).")
    sp_run.add_argument("--reports-dir", default="reports", help="Reports output directory.")
    sp_run.add_argument("--trial-root", default=None, help="Optional directory containing EEG trial tables.")
    sp_run.add_argument("--overwrite", action="store_true")

    sp_ver = sub.add_parser("verify", help="Run standalone independent verification on an output run directory.")
    sp_ver.add_argument("--run", required=True, help="Output run directory containing manifest.csv.")
    sp_ver.add_argument("--out-csv", default="reports/verification.csv", help="Path for verification CSV.")

    sp_rep = sub.add_parser("report", help="Summarize QC metrics and coverage from an output run directory.")
    sp_rep.add_argument("--run", required=True, help="Output run directory.")

    sp_sc = sub.add_parser("scale", help="Optional training-only robust scaling (disabled by default).")
    sp_sc.add_argument("--recording-dir", required=True, help="Exported recording directory.")
    sp_sc.add_argument("--training-manifest", required=True, help="CSV with training trial_uid values.")
    sp_sc.add_argument("--out", required=True, help="Separate output directory for scaled copy.")

    sp_fix = sub.add_parser("generate-fixtures", help="Generate deterministic clean & faulty synthetic EOG fixtures.")
    sp_fix.add_argument("--out", required=True, help="Directory for synthetic fixtures (outside real data).")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect":
            cfg = load_config(args.config)
            guard_output_path(args.reports_dir, args.source)
            records = discover(args.source, condition_filter=cfg["condition"], electrode_map=cfg["source"]["electrode_map"])
            inv_path = write_inventory_csv(records, Path(args.reports_dir) / "inventory.csv")
            n_elig = sum(1 for r in records if r.status == "ELIGIBLE")
            print(json.dumps({"inventory_csv": str(inv_path), "total": len(records), "eligible": n_elig, "config_hash": config_hash(cfg)}, indent=2))
            return 0 if n_elig > 0 else 2

        if args.command == "pilot":
            cfg = load_config(args.config)
            guard_output_path(args.out, args.source)
            guard_output_path(args.figures_dir, args.source)
            src = Path(args.source).expanduser().resolve()
            if src.is_file() or (src.is_dir() and (src / "signal.npy").is_file() and (src / "info.json").is_file()):
                target_path = src
            else:
                records = discover(src, condition_filter=cfg["condition"], electrode_map=cfg["source"]["electrode_map"])
                matches = [r for r in records if r.recording_id == args.recording or Path(r.path).stem == args.recording or r.path == args.recording]
                if not matches:
                    print(f"ERROR: Recording '{args.recording}' not found under {src}", file=sys.stderr)
                    return 2
                if matches[0].status != "ELIGIBLE":
                    print(f"ERROR: Recording '{args.recording}' is not ELIGIBLE ({matches[0].status}): {matches[0].reason}", file=sys.stderr)
                    return 2
                target_path = Path(matches[0].path)
            res = process_single_recording(
                target_path,
                cfg,
                args.out,
                fig_dir=args.figures_dir,
                trial_root=args.trial_root,
                overwrite=args.overwrite,
            )
            write_manifest(args.out, [res], source_root=src if src.is_dir() else src.parent)
            print(json.dumps({k: v for k, v in res.items() if k not in {"metadata", "raw_qc_stats", "welch_raw_4ch", "welch_raw_bp", "welch_filt_bp"}}, indent=2, default=str))
            return 0

        if args.command == "run":
            cfg = load_config(args.config)
            if args.condition != "realMove":
                raise ConfigError(f"Only --condition realMove is allowed, got {args.condition!r}")
            res = run_batch(
                args.source,
                cfg,
                args.out,
                reports_dir=args.reports_dir,
                trial_root=args.trial_root,
                condition_filter=args.condition,
                overwrite=args.overwrite,
            )
            print(json.dumps(res, indent=2))
            if res["n_eligible"] == 0 or res["n_failed"] > 0 or res["n_verification_failures"] > 0:
                return 2
            return 0

        if args.command == "verify":
            df = verify_run_independent(args.run, out_csv=args.out_csv)
            n_fail = int((df["status"] == "FAIL").sum()) if not df.empty else 1
            n_blk = int((df["status"] == "BLOCKED").sum()) if not df.empty else 0
            print(json.dumps({"verification_csv": args.out_csv, "total_checks": len(df), "failed": n_fail, "blocked": n_blk}, indent=2))
            return 0 if (n_fail == 0 and n_blk == 0) else 2

        if args.command == "report":
            import pandas as pd
            man_p = Path(args.run) / "manifest.csv"
            if not man_p.is_file():
                print(f"ERROR: Missing manifest.csv in {args.run}", file=sys.stderr)
                return 2
            man = pd.read_csv(man_p)
            print(man.to_string(index=False))
            return 0

        if args.command == "scale":
            res = run_scaling_for_recording(args.recording_dir, args.training_manifest, args.out)
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "generate-fixtures":
            paths = write_synthetic_suite(args.out)
            print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
            return 0

    except (ConfigError, PathGuardError) as exc:
        print(f"CONFIG/PATH ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
