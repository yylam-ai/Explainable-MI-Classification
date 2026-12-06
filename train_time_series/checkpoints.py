"""Persist only each fold's validation-selected winner."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__:
    from .reports import write_results_report
else:
    from reports import write_results_report


SELECTION_METRIC = "val_f1_score"
MODEL_COLUMNS = {"model_state", "model_pipeline", "model_extractors", "_test_probabilities",
                 "_scaler", "_sequence_lengths"}
SETTING_NAMES = (
    "PART_KEYS", "FEATURE_MODE", "USE_TEMPORAL_SUMMARY_FEATURES", "NUM_FEATURES",
    "NUM_NODE_FEATURES", "NUM_BASE_FEATURES", "NUM_BASE_NODE_FEATURES", "NUM_PARTS",
    "NUM_NODES", "MAX_SEQ_LEN", "MODEL_STATE_STRING", "MODEL_CONFIG",
)


def plain(value):
    """Keep metadata and neural checkpoints readable by standard JSON/PyTorch loaders."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def create_run(output_root, model_name, settings):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%f")
    output = Path(output_root) / model_name / stamp
    output.mkdir(parents=True, exist_ok=False)
    # Preserve the original overall-best export as well as the new fold checkpoints.
    (output / "weights").mkdir()
    write_json(output / "evaluation_config.json", dict(
        model_name=model_name, selection_metric=SELECTION_METRIC,
        validation_metric=settings["PRIMARY_METRIC"], param_grid=settings["param_grid"],
        data_csv_path=str(Path(settings["DATA_CSV_PATH"]).resolve()),
        feature_pickle_path=str(Path(settings["FEATURE_PICKLE_PATH"]).resolve()),
        model_settings={key: settings[key] for key in SETTING_NAMES if key in settings},
        seed=settings.get("SEED", 42),
        protocol="train_only_validation_f1_selection", classifier_fit="train",
        randomness=dict(deterministic_algorithms="warn_only", cudnn_benchmark=False),
        versions=dict(torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__),
    ))
    print(f"Clean training outputs: {output.resolve()}", flush=True)
    return output


def cpu_state(state):
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def result_metadata(row):
    return plain({key: value for key, value in row.items() if key not in MODEL_COLUMNS})


def make_manifest(subjects, fold, settings, model_name, scaler=None, stage="selection"):
    split_column = f"split_fold_{fold - 1}"
    manifest = dict(
        fold=fold, split_column=split_column,
        data_csv_path=str(Path(settings["DATA_CSV_PATH"]).resolve()),
        feature_pickle_path=str(Path(settings["FEATURE_PICKLE_PATH"]).resolve()),
        subjects={split: subjects.loc[subjects[split_column] == split, "SubjectID"].tolist()
                  for split in ("train", "val", "test")},
        model_settings={key: settings[key] for key in SETTING_NAMES if key in settings},
        scaler_fit="training_subjects_only", classifier_fit="train",
        selection_fit="train", selection_validation="val", seed=settings.get("SEED", 42),
    )
    manifest["counts"] = {key: len(value) for key, value in manifest["subjects"].items()}
    manifest["fit_subjects"] = manifest["subjects"]["train"]
    return manifest


def checkpoint_name(params, config):
    identity = json.dumps(plain(dict(params=params, config=config)), sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    return f"model_{digest}.pt"


def save_model_checkpoint(fold_dir, checkpoint, filename, selected=False):
    """Write one model and maintain a lightweight index of every saved candidate."""
    fold_dir = Path(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    path = Path(filename)
    final_name = f"{path.stem}_best{path.suffix}" if selected else filename
    checkpoint.update(selected=selected, checkpoint_file=final_name)
    temporary = fold_dir / (final_name + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, fold_dir / final_name)
    index_path = fold_dir / "checkpoint_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    if selected and filename != final_name:
        (fold_dir / filename).unlink(missing_ok=True)
        index.pop(filename, None)
    index[final_name] = {key: plain(checkpoint[key]) for key in (
        "fold", "best_params", "val_score", "validation_rank", "architecture_rank", "grid_index",
        "architecture", "stage", "selected", "checkpoint_file", "test_metrics",
    ) if key in checkpoint}
    write_json(index_path, index)
    return final_name


def build_checkpoint(candidate, manifest, settings, model_name, model_config,
                     scaler=None, sequence_lengths=None):
    params = candidate["best_params"]
    checkpoint = dict(
        model_name=model_name, model_config=plain(model_config(params)),
        model_settings=plain(manifest["model_settings"]),
        fold=manifest["fold"], best_params=plain(params),
        selection_mode="validation", selection_metric=SELECTION_METRIC,
        validation_metric=settings["PRIMARY_METRIC"],
        val_score=float(candidate["val_score"]), fold_manifest=plain(manifest),
        classification_threshold=0.5,
        stage=candidate.get("stage", "training"),
        test_metrics=plain({key: value for key, value in candidate.items() if key.startswith("test_")}),
    )
    if "rank" in candidate:
        checkpoint["validation_rank"] = int(candidate["rank"])
    for key in ("seed", "fold_seed", "selection_epoch", "grid_index"):
        if key in candidate:
            checkpoint[key] = plain(candidate[key])
    if "MODEL_STATE_STRING" in settings:
        checkpoint["architecture"] = settings["MODEL_STATE_STRING"]
    if "NUM_NODE_FEATURES" in settings:
        checkpoint["num_node_features"] = settings["NUM_NODE_FEATURES"]
    if "model_state" in candidate:
        checkpoint["model_state_dict"] = cpu_state(candidate["model_state"])
        checkpoint["scaler"] = (dict(
            mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), var=scaler.var_.tolist(),
            n_features_in=int(scaler.n_features_in_),
        ) if scaler is not None and params.get("use_scaler", False) else None)
    else:
        checkpoint.update(
            scaler=(dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                         var=scaler.var_.tolist(), n_features_in=int(scaler.n_features_in_))
                    if scaler is not None else None),
            pipeline=candidate["model_pipeline"],
            extractor_a2c_state_dict=cpu_state(candidate["model_extractors"][0].state_dict()),
            extractor_a4c_state_dict=cpu_state(candidate["model_extractors"][1].state_dict()),
            **sequence_lengths,
        )
    return checkpoint


def save_fold(output, candidates, subjects, fold, settings, model_name, model_config,
              scaler=None, sequence_lengths=None):
    """Save only the validation F1 winner and update the report.

    Ties retain validation-rank order. Rocket exports contain the fitted sklearn
    pipeline and need torch.load(..., weights_only=False) when loading a trusted file.
    """
    if not candidates:
        return None
    winner = max(candidates, key=lambda row: row["val_score"])
    candidates = [winner]
    manifest = make_manifest(subjects, fold, settings, model_name, scaler, winner.get("stage", "selection"))
    fold_dir = Path(output) / f"fold_{fold}"
    records = []
    winner_checkpoint = None
    for candidate in candidates:
        candidate_manifest = make_manifest(subjects, fold, settings, model_name, scaler,
                                            candidate.get("stage", "selection"))
        checkpoint = build_checkpoint(candidate, candidate_manifest, settings, model_name, model_config,
                                      candidate.get("_scaler", scaler),
                                      candidate.get("_sequence_lengths", sequence_lengths))
        name = checkpoint_name(candidate["best_params"], checkpoint["model_config"])
        selected = candidate is winner
        # An existing duplicate shortlist entry must not recreate the winner's plain file.
        if not selected and candidate["best_params"] == winner["best_params"]:
            name = checkpoint_name(winner["best_params"], checkpoint["model_config"])
            records.append(dict(result_metadata(candidate), selected=False,
                                checkpoint_file=f"{Path(name).stem}_best.pt"))
            continue
        filename = save_model_checkpoint(fold_dir, checkpoint, name, selected=selected)
        record = dict(result_metadata(candidate), selected=selected, checkpoint_file=filename)
        records.append(record)
        if selected:
            winner_checkpoint = checkpoint
            result = dict(record, selection_mode="validation", selection_metric=SELECTION_METRIC,
                          validation_metric=settings["PRIMARY_METRIC"], validation_rank=int(candidate["rank"]),
                          model_name=model_name, model_config=checkpoint["model_config"])
            if "architecture" in checkpoint:
                result["architecture"] = checkpoint["architecture"]
    write_json(fold_dir / "fold_manifest.json", manifest)
    write_json(fold_dir / "results.json", result)
    pd.DataFrame(records).to_csv(fold_dir / "validation_candidates.csv", index=False)
    # Expose test metrics for the validation winner only.
    pd.DataFrame([record for record in records if record["selected"]]).to_csv(
        fold_dir / "test_candidates.csv", index=False)
    if "_test_probabilities" in winner:
        split_column = f"split_fold_{fold - 1}"
        test = subjects.loc[subjects[split_column] == "test"]
        probabilities = np.asarray(winner["_test_probabilities"]).reshape(-1)
        pd.DataFrame(dict(
            SubjectID=test["SubjectID"].tolist(), MI_Label=test["MI_Label"].to_numpy(),
            probability=probabilities, prediction=(probabilities > 0.5).astype(int),
        )).to_csv(fold_dir / "test_predictions.csv", index=False)
    # Completed folds remain available if a later fold is interrupted.
    results = [json.loads(path.read_text()) for path in sorted(Path(output).glob("fold_*/results.json"))]
    frame = pd.DataFrame(results)
    frame.to_csv(Path(output) / "fold_metrics.csv", index=False)
    columns = [f"test_{metric}" for metric in settings["ALL_METRICS"]]
    frame[columns].agg(["mean", "std"]).to_csv(Path(output) / "summary.csv", index_label="statistic")
    report_name = Path(settings.get("FORMATTED_RESULTS_FILE_PATH", f"{model_name}.txt")).name
    write_results_report(results, Path(output) / report_name)
    print(f"Saved fold {fold} selected checkpoint: {fold_dir / result['checkpoint_file']}", flush=True)
    return winner_checkpoint
