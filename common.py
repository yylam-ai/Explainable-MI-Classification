"""Shared paths, reproducibility, metadata and saved subject partitions."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import random
import numpy as np
import pandas as pd
import torch
from dpnas.lib.Utility.temporal_folds import PART_KEYS, file_digest, split_fold_frames

VIEWS = ("A2C", "A4C")
MODELS = ("cnn", "gnn", "nasgnn", "nasgnn_mean_pool", "minirocket", "multirocket")


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_weights(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def load_config(path, *, for_training=True):
    """Load paths/settings; evaluation may read archived training-procedure metadata."""
    path = Path(path)
    config = json.loads(path.read_text())
    from paths import resolve_path
    # Paths in configs are relative to the project, independent of shell cwd.
    for key in ("split_csv", "data_root", "output_root"):
        value = Path(config[key])
        config[key] = str(resolve_path(value, path.parent))
    if not config["models"] or any(m not in MODELS for m in config["models"]):
        raise ValueError(f"models must be a nonempty subset of {MODELS}")
    if len(set(config["models"])) != len(config["models"]):
        raise ValueError("Duplicate models")
    if not 0 <= config["detector"]["augmentation_probability"] <= 1:
        raise ValueError("detector.augmentation_probability must be in [0,1]")
    if config["detector"]["annotation_stride"] < 1 or config["detector"]["input_size"] < 32:
        raise ValueError("Detector annotation stride must be positive and input size at least 32")
    for group in ("detector", "nas", "classifier"):
        for key in ("epochs", "patience", "batch_size"):
            if key in config[group] and config[group][key] < 1:
                raise ValueError(f"{group}.{key} must be positive")
    procedure = config["classifier"].get("procedure", "validation_only")
    if for_training and procedure != "validation_only":
        raise ValueError(f"Unknown classifier procedure: {procedure}")
    return config


def split_audit(subjects):
    runs = {}
    for fold in range(1, 6):
        frames = split_fold_frames(subjects, fold)
        runs[str(fold)] = {
            "subjects": {s: f.SubjectID.tolist() for s, f in frames.items()},
            "counts": {s: len(f) for s, f in frames.items()},
            "labels": {s: {str(int(k)): int(v) for k, v in f.MI_Label.value_counts().items()}
                       for s, f in frames.items()},
        }
    test_ids = [sid for run in runs.values() for sid in run["subjects"]["test"]]
    identical = [[a, b] for a in range(1, 6) for b in range(a + 1, 6)
                 if runs[str(a)]["subjects"] == runs[str(b)]["subjects"]]
    return dict(runs=runs, subjects=len(subjects), test_appearances=len(test_ids),
                distinct_test_subjects=len(set(test_ids)), identical_partitions=identical,
                protocol="saved_repeated_subject_holdout")


def fold_identity(subjects, fold, split_csv):
    frames = split_fold_frames(subjects, fold)
    return dict(fold=fold, split_column=f"split_fold_{fold - 1}",
                data_csv_sha256=file_digest(split_csv),
                subjects={s: f.SubjectID.tolist() for s, f in frames.items()},
                counts={s: len(f) for s, f in frames.items()},
                detector_fit="train", classifier_fit="train", scaler_fit="train",
                checkpoint_selection="validation_only", classification_threshold=0.5)
