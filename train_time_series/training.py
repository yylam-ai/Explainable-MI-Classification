"""Train-only fitting, validation selection, and reproducibility for classifiers."""

import argparse
import copy
import os
import pickle
import random
from pathlib import Path

# Set before creating a CUDA context (including when imported as a script).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

if __package__:
    from .checkpoints import create_run, save_fold, cpu_state
else:
    from checkpoints import create_run, save_fold, cpu_state


DEFAULT_SEED = 42


def seed_everything(seed):
    """Control Python, NumPy, Torch, and loader/sampler randomness.

    Warn for operations without a deterministic implementation, as some graph
    reductions on accelerators have no such implementation. CPU smoke tests are
    repeatable; cross-device/version bitwise equality is not promised.
    """
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be nonnegative and below 2**32.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_cli(main):
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    main(seed=args.seed)


class EarlyStopping:
    """Keep the first strictly best epoch; ties consume patience."""

    def __init__(self, patience=7, verbose=False, delta=0, path=None, trace_func=print):
        if patience < 1 or delta < 0:
            raise ValueError("Patience must be positive and delta nonnegative.")
        self.patience, self.verbose, self.delta = patience, verbose, delta
        self.path, self.trace_func = path, trace_func
        self.counter = self.epochs_seen = 0
        self.best_epoch = None
        self.best_score = self.best_model_state = None
        self.val_score_min = -np.inf
        self.early_stop = False

    def __call__(self, val_score, model):
        score = float(val_score)
        if not np.isfinite(score):
            raise ValueError("Validation score must be finite.")
        self.epochs_seen += 1
        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score
            self.best_epoch = self.epochs_seen
            self.save_checkpoint(score, model)
            self.counter = 0
        else:
            self.counter += 1
            self.early_stop = self.counter >= self.patience

    def save_checkpoint(self, val_score, model):
        self.best_model_state = cpu_state(model.state_dict())
        self.val_score_min = val_score
        if self.verbose:
            self.trace_func(f"Best validation score: {val_score:.6f}")


def split_frames(subjects, fold_idx):
    column = f"split_fold_{fold_idx}"
    if subjects.SubjectID.isna().any() or subjects.SubjectID.duplicated().any():
        raise ValueError("Expected one nonempty SubjectID per row.")
    if not subjects.MI_Label.isin([0, 1]).all():
        raise ValueError("Expected binary MI_Label values.")
    if not subjects[column].isin(["train", "val", "test"]).all():
        raise ValueError(f"Invalid split values in {column}.")
    frames = {key: subjects[subjects[column] == key].reset_index(drop=True)
              for key in ("train", "val", "test")}
    if any(frame.empty for frame in frames.values()):
        raise ValueError(f"Empty split in {column}.")
    return frames


def scale_features(raw_features, fit_subjects, part_keys):
    """Fit on the explicitly supplied subjects; transform all views identically."""
    arrays = [raw_features[view][subject][part]
              for subject in fit_subjects.SubjectID for view in ("A2C", "A4C")
              if subject in raw_features[view] for part in part_keys
              if part in raw_features[view][subject] and len(raw_features[view][subject][part])]
    if not arrays:
        raise ValueError("No fitting features found.")
    scaler = StandardScaler().fit(np.vstack(arrays))
    scaled = copy.deepcopy(raw_features)
    for view in ("A2C", "A4C"):
        for parts in scaled[view].values():
            for part in part_keys:
                if part in parts and len(parts[part]):
                    parts[part] = scaler.transform(parts[part])
    return scaler, scaled


def train_loader(dataset, frame, params, collate, workers=0):
    sampler = None
    if params.get("use_sampler", False):
        counts = frame.MI_Label.value_counts()
        weights = [1.0 / counts[label] for label in frame.MI_Label]
        sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double),
                                        len(weights), replacement=True)
    return DataLoader(dataset, batch_size=params["batch_size"], shuffle=sampler is None,
                      sampler=sampler, collate_fn=collate, num_workers=workers)


def train_neural_fold(settings, model_name, subjects, raw_features, fold_idx, grid, seed,
                      model_factory, dataset_factory, collate, output=None):
    frames = split_frames(subjects, fold_idx)
    fold_seed = seed
    scaler, features = scale_features(raw_features, frames["train"], settings["PART_KEYS"])
    candidates = []
    validation_grid = []
    run_epoch = settings["run_epoch"]
    for index, params in enumerate(grid):
        # Matching initial random state avoids confounding grid order with luck.
        seed_everything(fold_seed)
        data = features if params.get("use_scaler", True) else raw_features
        train_dataset = dataset_factory(frames["train"], data)
        val_dataset = dataset_factory(frames["val"], data)
        model = model_factory(params).to(settings["DEVICE"])
        loader = train_loader(train_dataset, frames["train"], params, collate)
        val_loader = DataLoader(val_dataset, batch_size=params["batch_size"],
                                shuffle=False, collate_fn=collate)
        optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                     weight_decay=params["weight_decay"])
        stopper = EarlyStopping(patience=settings["PATIENCE"])
        for epoch in range(params.get("epochs", settings.get("EPOCHS", 100))):
            run_epoch(model, loader, optimizer, nn.BCEWithLogitsLoss(), is_training=True)
            _, metrics = run_epoch(model, val_loader, None, nn.BCEWithLogitsLoss(), is_training=False)
            stopper(metrics[settings["PRIMARY_METRIC"]], model)
            if stopper.early_stop:
                break
        row = dict(fold=fold_idx + 1, val_score=stopper.best_score,
                   best_params=dict(params), model_state=stopper.best_model_state,
                   selection_epoch=stopper.best_epoch, grid_index=index + 1,
                   seed=seed, fold_seed=fold_seed, stage="training", classifier_fit="train",
                   training_procedure="validation_only")
        validation_grid.append({key: value for key, value in row.items() if key != "model_state"})
        candidates.append(row)
        candidates.sort(key=lambda item: item["val_score"], reverse=True)
        del candidates[1:]
        print(f"Fold {fold_idx + 1}, grid {index + 1}/{len(grid)}: validation F1={stopper.best_score:.4f}", flush=True)

    for rank, candidate in enumerate(candidates, 1):
        candidate["rank"] = rank
    winner = candidates[0]
    model = model_factory(winner["best_params"]).to(settings["DEVICE"])
    model.load_state_dict(winner["model_state"])
    test_features = features if winner["best_params"].get("use_scaler", True) else raw_features
    test_loader = DataLoader(dataset_factory(frames["test"], test_features),
                            batch_size=winner["best_params"]["batch_size"],
                            shuffle=False, collate_fn=collate)
    _, metrics, probabilities = run_epoch(model, test_loader, None, nn.BCEWithLogitsLoss(),
                                          is_training=False, return_predictions=True)
    winner.update({f"test_{key}": value for key, value in metrics.items()})
    winner["_test_probabilities"] = probabilities
    if output is not None:
        save_fold(output, candidates, subjects, fold_idx + 1, settings, model_name,
                  settings["checkpoint_model_config"], scaler=scaler)
        pd.DataFrame(validation_grid).to_csv(Path(output) / f"fold_{fold_idx + 1}" / "validation_grid.csv", index=False)
    return winner


def run_neural_experiment(settings, model_name, model_factory, dataset_factory, collate, seed):
    seed_everything(seed)
    settings = dict(settings, SEED=seed)
    output = create_run(settings["RESULTS_DIR"], model_name, settings)
    subjects = pd.read_csv(settings["DATA_CSV_PATH"])
    with open(settings["FEATURE_PICKLE_PATH"], "rb") as stream:
        raw_features = pickle.load(stream)
    grid = list(ParameterGrid(settings["param_grid"]))
    winners = [train_neural_fold(settings, model_name, subjects, raw_features, fold, grid, seed,
                                model_factory, dataset_factory, collate, output)
               for fold in range(settings["N_FOLDS"])]
    best = max(winners, key=lambda row: row["val_score"])
    torch.save(best["model_state"], output / "weights" / f"{model_name}.pkl")
    return output
