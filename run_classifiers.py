#!/usr/bin/env python3
"""Train the five requested classifiers using each saved fold's upstream results."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common import (ROOT, file_digest, fold_identity, load_config, split_audit,
                    split_fold_frames, write_json)
from classifiers import train_neural, train_rocket
from devices import training_device
from inputs import build_catalog
from paths import load_catalog
from progress import is_complete
from stages import load_features, require_complete, validate_prerequisites

# Public comparison names -> existing checkpoint/training model identifiers.
SELECTED_MODELS = {
    "cnn": "cnn", "gnn": "gnn", "minirocket": "minirocket",
    "multirocket": "multirocket", "nasgnn": "nasgnn",
}
METRICS = {
    "Sensitivity": "sensitivity", "Specificity": "specificity", "Precision": "precision",
    "F1-Score": "f1_score", "F2-Score": "f2_score", "Accuracy": "accuracy",
    "PR-AUC": "pr_auc", "ROC-AUC": "auc",
}


def validation_run(output):
    path = output / "config.json"
    return path.exists() and json.loads(path.read_text()).get("classifier", {}).get("procedure", "validation_only") == "validation_only"


def load_fold(output, subjects, fold):
    folder = output / f"fold_{fold}"
    identity = fold_identity(subjects, fold, output / "splits.csv")
    if json.loads((folder / "fold_manifest.json").read_text()) != identity:
        raise ValueError(f"Fold identity changed: {folder}")
    features, scaler, manifest = load_features(folder, identity)
    search = folder / "nas" / "gnn"
    require_complete(search, "nas", fold=fold, kind="gnn")
    if json.loads((search / "fold_manifest.json").read_text()) != manifest:
        raise ValueError(f"NAS feature identity changed: {search}")
    architecture = json.loads((search / "best_architecture.json").read_text())
    if architecture.get("fold") != fold or not architecture.get("net"):
        raise ValueError(f"NAS architecture fold/definition changed: {search}")
    return features, scaler, manifest, architecture["net"]


def preflight(output, folds):
    config = load_config(output / "config.json")
    if not set(SELECTED_MODELS.values()) <= set(config["models"]):
        raise ValueError("The saved run must configure all five requested classifier models")
    if config["threads"] < 1 or config["workers"] < 0:
        raise ValueError("threads must be positive and workers nonnegative")
    settings = config["classifier"]
    if settings["metric"] not in ("accuracy", "f1_score", "pr_auc"):
        raise ValueError("Unknown classifier selection metric")
    if settings["max_grid_candidates"] is not None and settings["max_grid_candidates"] < 1:
        raise ValueError("classifier.max_grid_candidates must be positive or null")
    torch.set_num_threads(config["threads"])
    for relative, digest in json.loads((output / "source_hashes.json").read_text()).items():
        if file_digest(ROOT / relative) != digest:
            raise ValueError(f"Source changed since run: {relative}")
    if file_digest(output / "splits.csv") != file_digest(config["split_csv"]):
        raise ValueError("Saved/current split differs from original run")
    subjects = pd.read_csv(output / "splits.csv")
    split_audit(subjects)
    if build_catalog(subjects, config) != load_catalog(output):
        raise ValueError("Resume inputs differ from original run")
    # Restrict prerequisites to the five comparison models.
    validate_prerequisites(output, folds, dict(config, models=list(SELECTED_MODELS.values())), "classifier")
    for fold in folds:
        features, _, manifest, architecture = load_fold(output, subjects, fold)
        del features
        for label, name in SELECTED_MODELS.items():
            location = output / f"fold_{fold}/classifiers" / name
            done = is_complete(location, fold=fold, model=name)
            if done:
                if json.loads((location / "fold_manifest.json").read_text()) != manifest:
                    raise ValueError(f"Classifier feature identity changed: {location}")
                if name == "nasgnn":
                    result = json.loads((location / "results.json").read_text())
                    if result.get("architecture") != architecture:
                        raise ValueError(f"Classifier NAS architecture changed: {location}")
            print(f"Fold {fold} {label}: {'complete; will skip' if done else 'pending/resumable'}; "
                  f"device={training_device(config, 'classifier', name)}", flush=True)
        print(f"Fold {fold}: features, detector weights and GNN NAS provenance verified", flush=True)
        print(f"Fold {fold}: single validation-selected NAS winner", flush=True)
    return subjects, config


def summarize(output):
    """Summarize the five validation-selected classifiers."""
    if not validation_run(output):
        raise ValueError("Classifier comparison requires classifier.procedure=validation_only")
    config = json.loads((output / "config.json").read_text())
    selection_metric = config["classifier"]["metric"]
    destination = output / "classifier_comparison"
    records, predictions, comparison, summaries, confusion = [], [], [], [], []
    progress = {str(fold): {} for fold in range(1, 6)}
    for label, name in SELECTED_MODELS.items():
        model_rows = []
        for fold in range(1, 6):
            location = output / f"fold_{fold}/classifiers" / name
            done = is_complete(location, fold=fold, model=name)
            progress[str(fold)][label] = done
            if not done:
                continue
            row = json.loads((location / "results.json").read_text())
            if row.get("training_procedure") != "validation_only":
                raise ValueError(f"Classifier training procedure differs from this run: {location}")
            if row["fold"] != fold or row["model"] != name:
                raise ValueError(f"Classifier result identity changed: {location}")
            record = dict(row, model=label, training_model=name)
            records.append(record)
            model_rows.append(record)
            frame = pd.read_csv(location / "test_predictions.csv")
            frame["fold"], frame["model"], frame["training_model"] = fold, label, name
            predictions.append(frame)
        if not model_rows:
            continue
        group = pd.DataFrame(model_rows)
        percentages = dict(Model=label)
        for title, metric in METRICS.items():
            values = group[f"test_{metric}"]
            percentages[title] = float(values.mean() * 100)
            summaries.append(dict(model=label, metric=metric, folds=len(group),
                                  mean=float(values.mean()),
                                  std=None if len(group) < 2 else float(values.std(ddof=1))))
        comparison.append(dict(percentages, Folds=len(group)))
        confusion.append(dict(model=label, folds=len(group),
                              **{k: int(group[f"test_{k}"].sum()) for k in ("tn", "fp", "fn", "tp")}))
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(destination / "fold_metrics.csv", index=False)
    pd.DataFrame(comparison, columns=["Model", *METRICS, "Folds"]).to_csv(
        destination / "comparison.csv", index=False)
    pd.DataFrame(summaries, columns=["model", "metric", "folds", "mean", "std"]).to_csv(
        destination / "summary.csv", index=False)
    pd.DataFrame(confusion, columns=["model", "folds", "tn", "fp", "fn", "tp"]).to_csv(
        destination / "summed_confusion_counts.csv", index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(destination / "test_predictions.csv", index=False)
    complete = all(all(state.values()) for state in progress.values())
    write_json(destination / "progress.json", dict(
        models=SELECTED_MODELS, training_procedure="validation_only", folds=progress, all_five_folds_complete=complete,
        metric_units="comparison.csv percentages; summary.csv fractions",
        aggregation="arithmetic means of completed-fold test metrics; repeated test appearances retained"))
    headers = ["Model", *METRICS]
    cells = [[row["Model"], *[f"{row[title]:.4f}" for title in METRICS]] for row in comparison]
    widths = [max([len(title), *[len(row[i]) for row in cells]]) for i, title in enumerate(headers)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    line = lambda row: "| " + " | ".join(str(value).ljust(width) for value, width in zip(row, widths)) + " |"
    lines = ["Mean test metrics (%), including PR-AUC and ROC-AUC.",
             f"Selection: validation {selection_metric}; train-only fitting.",
             border, line(headers), border]
    for row in cells:
        lines.extend([line(row), border])
    lines.append("Completed folds: " + ", ".join(f"{label} {sum(s[label] for s in progress.values())}/5"
                                               for label in SELECTED_MODELS))
    lines.append("nasgnn uses the single validation-selected NAS winner in each fold.")
    if not complete:
        lines.append("PARTIAL: the table includes only completed folds; pending models have no row yet.")
    text = "\n".join(lines) + "\n"
    (destination / "comparison.txt").write_text(text)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True, help="Saved detector/features/NAS run")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify all prerequisites without training or writing")
    mode.add_argument("--summarize-only", action="store_true", help="Refresh selected-model result tables without training")
    args = parser.parse_args(argv)
    if len(set(args.folds)) != len(args.folds):
        parser.error("Specify each fold once")
    output = args.resume.resolve()
    subjects, config = preflight(output, args.folds)
    if args.check:
        print("Checks passed. No training started.", flush=True)
        return output
    if args.summarize_only:
        print(summarize(output), flush=True)
        return output
    write_json(output / "classifier_comparison/selection.json", dict(
        models=SELECTED_MODELS, source=str(Path(__file__).relative_to(ROOT)),
        source_sha256=file_digest(__file__), saved_config_sha256=file_digest(output / "config.json"),
        training_procedure="validation_only",
        validation_metrics={name: config["classifier"]["metric"] for name in SELECTED_MODELS},
        selection=f"validation_{config['classifier']['metric']}", multirocket_refit=False))
    try:
        for fold in args.folds:
            features, scaler, manifest, architecture = load_fold(output, subjects, fold)
            frames = split_fold_frames(subjects, fold)
            for label, name in SELECTED_MODELS.items():
                location = output / f"fold_{fold}/classifiers" / name
                if is_complete(location, fold=fold, model=name):
                    print(f"Fold {fold} {label} already complete; skipping", flush=True)
                    continue
                device = training_device(config, "classifier", name)
                print(f"Fold {fold} classifier {label}: device={device}", flush=True)
                if name in ("minirocket", "multirocket"):
                    train_rocket(name, subjects, frames, features, scaler, manifest, config, location, device)
                else:
                    train_neural(name, frames, features, scaler, manifest, config, location, device,
                                 architecture if name == "nasgnn" else None)
                summarize(output)
            del features
    finally:
        print(summarize(output), flush=True)
    return output


if __name__ == "__main__":
    main()
