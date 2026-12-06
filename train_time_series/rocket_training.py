"""Train-only Rocket fitting and held-out validation selection without refitting."""

import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .checkpoints import create_run, save_fold
    from .training import seed_everything, split_frames, scale_features
else:
    from checkpoints import create_run, save_fold
    from training import seed_everything, split_frames, scale_features


def assemble_sequences(subjects, raw, settings):
    """Per-subject summaries do not learn anything across patients."""
    sequences = {view: [] for view in ("A2C", "A4C")}
    for subject in subjects.SubjectID:
        for view in sequences:
            parts = raw[view].get(subject, {})
            length = next((len(parts[key]) for key in settings["PART_KEYS"]
                           if key in parts and len(parts[key])), 0)
            if not length:
                sequences[view].append(np.zeros((settings["NUM_FEATURES"], 1)))
                continue
            processed = []
            for key in settings["PART_KEYS"]:
                values = parts.get(key)
                if values is None or not len(values):
                    values = np.zeros((length, settings["NUM_BASE_FEATURES"]))
                if settings["USE_TEMPORAL_SUMMARY_FEATURES"]:
                    summary = np.concatenate([values.mean(0), values.std(0)])
                    values = np.concatenate([values, np.tile(summary, (length, 1))], axis=1)
                processed.append(values)
            sequences[view].append(np.concatenate(processed, axis=1).T)
    return sequences


def fit_rocket(settings, factory, sequences, fit_indices, params, seed):
    """Freeze lengths and learned extractor biases using fitting subjects only."""
    seed_everything(seed)
    features, extractors, lengths = [], [], {}
    for view in ("A2C", "A4C"):
        max_len = max(sequences[view][i].shape[1] for i in fit_indices)
        # Both implementations use width-nine kernels.
        max_len = max(9, max_len)
        lengths[f"max_len_{view.lower()}"] = max_len
        tensor = torch.from_numpy(settings["pad_sequences"](
            [sequences[view][i] for i in fit_indices], max_len)).float()
        extractor = factory(c_in=settings["NUM_FEATURES"], seq_len=max_len,
                            num_features=params["num_kernels"]).to(settings["DEVICE"])
        # Do not let the first extraction batch implicitly determine the biases.
        extractor.fit(tensor)
        features.append(settings["extract_features_in_batches"](
            extractor, tensor, params["batch_size"], settings["DEVICE"]))
        extractors.append(extractor)
    return torch.cat(features, dim=1).numpy(), tuple(extractors), lengths


def transform_rocket(settings, sequences, indices, params, extractors, lengths):
    features = []
    for view, extractor in zip(("A2C", "A4C"), extractors):
        tensor = torch.from_numpy(settings["pad_sequences"](
            [sequences[view][i] for i in indices], lengths[f"max_len_{view.lower()}"])).float()
        features.append(settings["extract_features_in_batches"](
            extractor, tensor, params["batch_size"], settings["DEVICE"]))
    return torch.cat(features, dim=1).numpy()


def make_pipeline(params, seed):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logisticregression", LogisticRegression(
            C=params["C"], penalty=params["penalty"], class_weight="balanced",
            random_state=seed, solver="liblinear", max_iter=1000)),
    ])


def run_rocket_experiment(settings, model_name, factory, seed):
    seed_everything(seed)
    settings = dict(settings, SEED=seed)
    output = create_run(settings["RESULTS_DIR"], model_name, settings)
    subjects = pd.read_csv(settings["DATA_CSV_PATH"])
    with open(settings["FEATURE_PICKLE_PATH"], "rb") as stream:
        raw = pickle.load(stream)
    grid_settings = {key.split("__")[-1]: value for key, value in settings["param_grid"].items()}
    grid = list(ParameterGrid(grid_settings))
    winners = []
    for fold_idx in range(settings["N_FOLDS"]):
        frames = split_frames(subjects, fold_idx)
        scaler, features = scale_features(raw, frames["train"], settings["PART_KEYS"])
        sequences = assemble_sequences(subjects, features, settings)
        column = f"split_fold_{fold_idx}"
        indices = {key: subjects.index[subjects[column] == key].tolist()
                   for key in ("train", "val", "test")}
        fold_seed = seed
        candidates, validation_grid = [], []
        for index, params in enumerate(grid):
            X_train, extractors, lengths = fit_rocket(
                settings, factory, sequences, indices["train"], params, fold_seed)
            pipeline = make_pipeline(params, fold_seed)
            pipeline.fit(X_train, subjects.MI_Label.iloc[indices["train"]])
            X_val = transform_rocket(settings, sequences, indices["val"], params, extractors, lengths)
            metrics = settings["calculate_metrics"](
                subjects.MI_Label.iloc[indices["val"]].to_numpy(), pipeline.predict_proba(X_val)[:, 1])
            row = dict(fold=fold_idx + 1, val_score=float(metrics["f1_score"]),
                       best_params=dict(params), model_pipeline=pipeline, model_extractors=extractors,
                       _sequence_lengths=lengths, seed=seed, fold_seed=fold_seed,
                       grid_index=index + 1, stage="training", classifier_fit="train",
                       training_procedure="validation_only")
            validation_grid.append(dict(grid_index=index + 1, **params, val_score=row["val_score"]))
            candidates.append(row)
            candidates.sort(key=lambda item: item["val_score"], reverse=True)
            del candidates[1:]
            print(f"Fold {fold_idx + 1}, grid {index + 1}/{len(grid)}: validation F1={row['val_score']:.4f}", flush=True)

        for rank, row in enumerate(candidates, 1):
            row["rank"] = rank
        winner = candidates[0]
        params = winner["best_params"]
        pipeline, extractors, lengths = (winner["model_pipeline"], winner["model_extractors"],
                                         winner["_sequence_lengths"])
        X_test = transform_rocket(settings, sequences, indices["test"], params, extractors, lengths)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = settings["calculate_metrics"](subjects.MI_Label.iloc[indices["test"]].to_numpy(), probabilities)
        winner.update(model_pipeline=pipeline, model_extractors=extractors,
                      _sequence_lengths=lengths, _test_probabilities=probabilities,
                      _scaler=scaler,
                      **{f"test_{key}": value for key, value in metrics.items()})
        save_fold(output, candidates, subjects, fold_idx + 1, settings, model_name,
                  lambda p: dict(c_in=settings["NUM_FEATURES"], num_features=p["num_kernels"]),
                  scaler=scaler)
        pd.DataFrame(validation_grid).to_csv(output / f"fold_{fold_idx + 1}" / "validation_grid.csv", index=False)
        winners.append(winner)

    best = max(winners, key=lambda row: row["val_score"])
    torch.save(dict(pipeline=best["model_pipeline"],
                    extractor_a2c_state_dict=best["model_extractors"][0].state_dict(),
                    extractor_a4c_state_dict=best["model_extractors"][1].state_dict(),
                    params=best["best_params"], scaler=best["_scaler"], **best["_sequence_lengths"]),
               output / "weights" / f"{model_name}.pkl")
    return output
