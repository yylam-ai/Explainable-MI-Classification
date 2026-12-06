"""Fold identities shared by temporal NAS and its final evaluation.

Public fold numbers are 1..5; the existing CSV columns are split_fold_0..4.
"""

import hashlib
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_CSV_PATH = PROJECT_ROOT / "DataSplits/gnn_temporal_data_part_features/synchronized_temporal_gnn_data_5fold.csv"
FEATURE_PICKLE_PATH = PROJECT_ROOT / "DataSplits/gnn_temporal_data_part_features/temporal_geometric_part_features.pkl"
PART_KEYS = [
    "left_part_2", "left_part_3", "left_part_4",
    "right_part_2", "right_part_3", "right_part_4",
]


def split_fold_frames(full_df, fold):
    if fold not in range(1, 6):
        raise ValueError("Fold must be between 1 and 5 (inclusive).")
    column = f"split_fold_{fold - 1}"
    required = {"SubjectID", "MI_Label", column}
    if not required.issubset(full_df.columns):
        raise ValueError(f"Missing CSV columns: {sorted(required - set(full_df.columns))}")
    if full_df["SubjectID"].isna().any() or full_df["SubjectID"].duplicated().any():
        raise ValueError("Expected one row per subject, with a nonempty SubjectID.")
    if not full_df["MI_Label"].isin([0, 1]).all():
        raise ValueError("MI_Label must contain binary labels 0 and 1.")
    if not full_df[column].isin(["train", "val", "test"]).all():
        raise ValueError(f"Invalid or missing split values in {column}.")
    frames = {
        split: full_df[full_df[column] == split].reset_index(drop=True)
        for split in ("train", "val", "test")
    }
    if any(frame.empty for frame in frames.values()):
        raise ValueError(f"Fold {fold} has an empty train, validation, or test split.")
    return frames


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fold_manifest(frames, fold, csv_path, feature_path):
    return {
        "fold": fold,
        "split_column": f"split_fold_{fold - 1}",
        "data_csv_path": str(Path(csv_path).resolve()),
        "feature_pickle_path": str(Path(feature_path).resolve()),
        "data_csv_sha256": file_digest(csv_path),
        "feature_pickle_sha256": file_digest(feature_path),
        "feature_mode": "all",
        "use_temporal_summary": True,
        "num_node_features": 27,
        "scaler_fit": "training_subjects_only",
        "use_sampler": False,
        "subjects": {split: frame["SubjectID"].tolist() for split, frame in frames.items()},
        "counts": {split: len(frame) for split, frame in frames.items()},
    }


def write_json(path, value):
    """Replace a small metadata file only after its contents have been written."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def validate_manifest(saved, current):
    # Paths may change when a run is moved; content and split identities may not.
    for key in (
        "fold", "split_column", "data_csv_sha256", "feature_pickle_sha256",
        "feature_mode", "use_temporal_summary", "num_node_features",
        "scaler_fit", "use_sampler", "subjects",
    ):
        if saved.get(key) != current.get(key):
            raise ValueError(f"Search/evaluation data mismatch for {key!r}.")


def validate_replay_source(replay_path, current, allow_legacy=False):
    manifest_path = Path(replay_path).parent / "fold_manifest.json"
    if manifest_path.is_file():
        validate_manifest(json.loads(manifest_path.read_text()), current)
    elif not allow_legacy:
        raise ValueError(
            f"No fold_manifest.json beside {replay_path}. Old runs do not reliably identify "
            "their fold. Map the file to a fold explicitly and use --allow_legacy_results "
            "only after checking its original split."
        )
