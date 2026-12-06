#!/usr/bin/env python3
"""Train the complete subject-level pipeline on the five existing saved runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from common import (HERE, ROOT, file_digest,
                    load_config, split_audit, write_json)
from stages import execute_fold, update_status, validate_prerequisites
from progress import is_complete
from paths import stored_config, stored_catalog, load_catalog, run_path_metadata
from devices import training_device
import pandas as pd
import torch
from inputs import build_catalog


def summarize(output):
    rows, detector_rows, appearances = [], [], []
    for path in sorted(output.glob("fold_*/classifiers/*/results.json")):
        if not is_complete(path.parent):
            continue
        rows.append(json.loads(path.read_text()))
        predictions = pd.read_csv(path.parent / "test_predictions.csv")
        predictions["fold"] = rows[-1]["fold"]
        predictions["model"] = rows[-1]["model"]
        appearances.append(predictions)
    for path in sorted(output.glob("fold_*/detectors/*/results.json")):
        if not is_complete(path.parent):
            continue
        result = json.loads(path.read_text())
        detector_rows.append(dict(fold=result["fold"], view=result["view"],
                                  best_epoch=result["best_epoch"],
                                  val_error=result["validation"]["keypoint_error_pixels_224"],
                                  test_error=result["test"]["keypoint_error_pixels_224"]))
    if detector_rows:
        pd.DataFrame(detector_rows).to_csv(output / "detector_metrics.csv", index=False)
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(appearances, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    summary, matrices = [], []
    for model, group in table.groupby("model", sort=False):
        for column in group.columns:
            if column.startswith("test_") and column not in ("test_tn", "test_fp", "test_fn", "test_tp"):
                summary.append(dict(model=model, metric=column[5:], runs=len(group),
                                    mean=group[column].mean(), std=group[column].std(ddof=1)))
        matrices.append(dict(model=model, runs=len(group),
                             **{key: int(group[f"test_{key}"].sum()) for key in ("tn", "fp", "fn", "tp")}))
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(matrices).to_csv(output / "summed_confusion_counts.csv", index=False)
    from run_classifiers import validation_run, summarize as summarize_comparison
    if validation_run(output):
        summarize_comparison(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON configuration; resume defaults to the saved configuration")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--output", type=Path, help="New output directory (never overwrite a run)")
    parser.add_argument("--preflight", action="store_true", help="Check saved splits and every source input; no training")
    parser.add_argument("--stage", choices=("all", "detector", "features", "nas", "classifier"), default="all",
                        help="Run one stage or the full pipeline; detector includes feature generation")
    parser.add_argument("--resume", type=Path, help="Continue completed stages and saved training progress in this run")
    parser.add_argument("--status", action="store_true", help="Show completion status for --resume without training")
    args = parser.parse_args(argv)
    if len(set(args.folds)) != len(args.folds):
        parser.error("Specify each fold once")
    if args.resume and (args.output or args.preflight):
        parser.error("--resume cannot be combined with --output or --preflight")
    if args.status and not args.resume:
        parser.error("--status requires --resume")
    if args.stage in ("nas", "classifier", "features") and not args.resume and not args.preflight:
        parser.error(f"--stage {args.stage} requires --resume with an existing run")
    config_path = args.config or (args.resume / "config.json" if args.resume else HERE / "config.json")
    config = load_config(config_path)
    if config["threads"] < 1 or config["workers"] < 0:
        parser.error("threads must be positive and workers nonnegative")
    for value in (config["nas"]["max_trials"], config["classifier"]["max_grid_candidates"]):
        if value is not None and value < 1:
            parser.error("Trial/grid limits must be positive or null")
    if config["classifier"]["metric"] not in ("accuracy", "f1_score", "pr_auc"):
        parser.error("classifier.metric must be accuracy, f1_score or pr_auc")
    torch.set_num_threads(config["threads"])
    subjects = pd.read_csv(config["split_csv"])
    audit = split_audit(subjects)
    print(f"Saved splits: {audit['subjects']} subjects; {audit['test_appearances']} test appearances "
          f"from {audit['distinct_test_subjects']} subjects", flush=True)
    catalog = build_catalog(subjects, config)
    print("Validated paired cycles, annotations, frame bounds and labels.", flush=True)
    if args.resume:
        output = args.resume.resolve()
        saved_config = load_config(output / "config.json")
        if saved_config != config or file_digest(output / "splits.csv") != file_digest(config["split_csv"]):
            raise ValueError("Resume configuration/split differs from the original run")
        if load_catalog(output) != catalog:
            raise ValueError("Resume inputs differ from original run")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%f")
        output = args.output.resolve() if args.output else Path(config["output_root"]) / stamp
        output.mkdir(parents=True, exist_ok=False)
        shutil.copy2(config["split_csv"], output / "splits.csv")
        write_json(output / "config.json", stored_config(config))
        write_json(output / "run_paths.json", run_path_metadata(output, config))
        write_json(output / "split_audit.json", audit)
        write_json(output / "input_catalog.json", stored_catalog(catalog))
        # Record the actual source content used, including imported project code.
        paths = list(HERE.glob("*.py")) + list((HERE / "detector_model").glob("*.py"))
        paths += list((ROOT / "train_time_series").glob("*.py"))
        paths += list((ROOT / "dpnas/lib").rglob("*.py"))
        write_json(output / "source_hashes.json", {str(p.relative_to(ROOT)): file_digest(p) for p in paths})
    print(f"Outputs: {output}", flush=True)
    if args.preflight:
        write_json(output / "preflight.json", dict(status="passed", training_started=False, folds=args.folds))
        return output
    if args.resume:
        for relative, digest in json.loads((output / "source_hashes.json").read_text()).items():
            if file_digest(ROOT / relative) != digest:
                raise ValueError(f"Source changed since run: {relative}")
    device = training_device(config, "detector")
    print(f"Device policy: {'original training scripts per stage/model' if config['device'] == 'auto' else config['device']}", flush=True)
    completed = update_status(output, config)
    if args.status:
        status = json.loads((output / "progress.json").read_text())
        for fold, state in status["folds"].items():
            print(f"Fold {fold}: detectors {sum(state['detectors'].values())}/2, "
                  f"features {'complete' if state['features'] else 'pending'}, "
                  f"NAS {sum(state['nas'].values())}/{len(state['nas'])}, "
                  f"classifiers {sum(state['classifiers'].values())}/{len(state['classifiers'])}")
        return output
    validate_prerequisites(output, args.folds, config, args.stage)
    try:
        for fold in args.folds:
            if fold in completed:
                print(f"Fold {fold} already complete; skipping", flush=True)
                continue
            execute_fold(fold, subjects, catalog, config, output, device, stage=args.stage,
                         on_update=lambda: summarize(output))
    finally:
        summarize(output)
        update_status(output, config)
    return output


if __name__ == "__main__":
    main()
