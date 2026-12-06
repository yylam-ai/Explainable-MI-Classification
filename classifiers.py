"""Reuse current model/dataset definitions with train-only, validation-only selection."""
import importlib
import re
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import ParameterGrid
from common import PART_KEYS, VIEWS, cpu_state, save_weights, seed_all, write_json
from train_time_series.training import EarlyStopping
from train_time_series.nasgnn import calculate_metrics
from progress import capture_rng, restore_rng, save_progress, load_progress, complete
from feature_geometry import feature_definition
from devices import CLASSIFIER_MODULES, device_metadata


def adapter(name, device, architecture=None):
    """Construct the existing architectures without invoking their legacy main()."""
    source = "nasgnn" if name in ("nasgnn", "nasgnn_mean_pool") else name
    module_path = f"train_time_series.{source}"
    module = importlib.import_module(module_path)
    if name == "cnn":
        model_config = module.checkpoint_model_config
        factory = lambda p: module.SpatioTemporalCNN(**model_config(p))
        dataset = module.EchoImageDataset
    elif name == "gnn":
        model_config = module.checkpoint_model_config
        factory = lambda p: module.SpatioTemporalGNN(**model_config(p))
        dataset = module.EchoCycleDataset
    elif name in ("nasgnn", "nasgnn_mean_pool"):
        if not architecture:
            raise ValueError("NAS-GNN requires this fold's search result")
        if name == "nasgnn_mean_pool":
            architecture = re.sub(r"Temp\([^)]+\)", "Temp(mean)", architecture)
        model_settings = module.model_config(architecture)
        model_config = lambda p: dict(model_settings)
        factory = lambda p: module.DynamicSpatioTemporalGNN(module.NUM_NODE_FEATURES, model_settings)
        dataset = module.EchoCycleDataset
    else:
        raise ValueError(f"Unknown neural classifier: {name}")
    return SimpleNamespace(factory=factory, dataset=dataset, config=model_config,
                           collate=(module.collate_temporal_graphs if source == "nasgnn"
                                    else module.collate_training_batch), grid=module.param_grid,
                           architecture=architecture, source=module_path.replace(".", "/") + ".py",
                           image=name == "cnn", device=device)


def make_loader(adapt, frame, features, batch_size, workers=0, training=False):
    return DataLoader(adapt.dataset(frame, features), batch_size=batch_size, shuffle=training,
                      collate_fn=adapt.collate, num_workers=workers)


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    labels, probabilities, total, count = [], [], 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for a2c, a4c, y in loader:
            if isinstance(a2c, torch.Tensor):
                a2c, a4c = a2c.to(device), a4c.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(a2c, a4c).reshape(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y.to(device).reshape(-1))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite classifier loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            labels.append(y.detach().cpu().reshape(-1))
            probabilities.append(torch.sigmoid(logits).detach().cpu())
            total += loss.item() * len(y)
            count += len(y)
    if not count:
        raise ValueError("Empty classifier dataset")
    y, probability = torch.cat(labels), torch.cat(probabilities)
    metrics = calculate_metrics(y, probability)
    return total / count, metrics, y.numpy(), probability.numpy()


def fit_candidate(adapt, frames, features, params, epochs, patience, metric, seed,
                  workers=0, initializer=None, progress_path=None):
    """No test frame/loader is accessed by search or grid training."""
    seed_all(seed)
    model = adapt.factory(params).to(adapt.device)
    if initializer is not None:
        initializer.init_model(model)
    train = make_loader(adapt, frames["train"], features, params["batch_size"], workers, True)
    val = make_loader(adapt, frames["val"], features, params["batch_size"], workers)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    stopping = EarlyStopping(patience=patience)
    history = []
    identity = dict(params=params, epochs=epochs, patience=patience, metric=metric,
                    training_device=str(adapt.device),
                    seed=seed, architecture=adapt.architecture if hasattr(adapt, "architecture") else None,
                    subjects={key: frame.SubjectID.tolist() for key, frame in frames.items()})
    saved = load_progress(progress_path, identity) if progress_path is not None else None
    start = 1
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        for key, value in saved["stopping"].items():
            setattr(stopping, key, value)
        history, start = saved["history"], saved["epoch"] + 1
        restore_rng(saved["rng"])
        print(f"Resuming classifier candidate at epoch {start}", flush=True)
    for number in range(start, epochs + 1):
        if stopping.early_stop:
            break
        loss, train_metrics, _, _ = run_epoch(model, train, adapt.device, optimizer)
        val_loss, metrics, _, _ = run_epoch(model, val, adapt.device)
        stopping(metrics[metric], model)
        history.append(dict(epoch=number, train_loss=loss, val_loss=val_loss,
                            train_score=train_metrics[metric], val_score=metrics[metric]))
        if progress_path is not None:
            save_progress(progress_path, identity, epoch=number,
                          model_state_dict=cpu_state(model), optimizer_state_dict=optimizer.state_dict(),
                          stopping={key: getattr(stopping, key) for key in (
                              "counter", "epochs_seen", "best_epoch", "best_score", "best_model_state",
                              "val_score_min", "early_stop")}, history=history, rng=capture_rng())
        if stopping.early_stop:
            break
    return dict(state=stopping.best_model_state, val_score=float(stopping.best_score),
                best_epoch=stopping.best_epoch, epochs_trained=len(history), history=history,
                params=dict(params))


def classifier_seed(config, fold):
    return config["classifier"].get("seed", config["seed"] + fold - 1)


def checkpoint(candidate, adapt, name, manifest, scaler, config):
    device_info = (device_metadata(config, "classifier", name) if name in CLASSIFIER_MODULES
                   else dict(training_device=str(adapt.device)))
    return dict(model_name=name, model_state_dict=candidate["state"],
                model_config=adapt.config(candidate["params"]), architecture=adapt.architecture,
                source=adapt.source, fold=manifest["fold"], fold_manifest=manifest,
                feature_definition=feature_definition(),
                **device_info,
                num_node_features=27, feature_settings=dict(part_keys=PART_KEYS, base_features=9,
                    use_temporal_summary=True, max_seq_len=100),
                scaler=scaler, best_params=candidate["params"], best_epoch=candidate["best_epoch"],
                val_score=candidate["val_score"], seed=classifier_seed(config, manifest["fold"]),
                classifier_fit="train", training_procedure=config["classifier"].get("procedure", "validation_only"), selection_mode="validation",
                selection_metric=config["classifier"]["metric"], classification_threshold=0.5)


def train_neural(name, frames, features, scaler, manifest, config, output, device, architecture=None):
    output.mkdir(parents=True, exist_ok=True)
    adapt = adapter(name, device, architecture)
    settings = config["classifier"]
    grid = dict(adapt.grid)
    overrides = settings.get("grid_overrides", {}).get(name, {})
    if set(overrides) - set(grid):
        raise ValueError(f"Unknown grid overrides for {name}: {set(overrides) - set(grid)}")
    grid.update(overrides)
    # All models use this fold's common, training-fitted feature scaler and shuffle.
    grid.update(use_scaler=[True], use_sampler=[False])
    if "epochs" in grid:
        grid["epochs"] = [settings["epochs"]]
    candidates = list(ParameterGrid(grid))
    limit = settings.get("max_grid_candidates")
    if limit is not None:
        candidates = candidates[:limit]
    if not candidates:
        raise ValueError("Empty classifier grid")
    winner, rows = None, []
    progress_path = output / "selection_state.pt"
    progress_identity = dict(model=name, manifest=manifest, grid=candidates, architecture=architecture,
                             procedure=settings.get("procedure"), metric=settings["metric"],
                             seed=classifier_seed(config, manifest["fold"]), epochs=settings["epochs"], patience=settings["patience"],
                             training_device=str(device))
    saved = load_progress(progress_path, progress_identity)
    if saved is not None:
        winner, rows = saved["winner"], saved["rows"]
    for index, params in enumerate(candidates, 1):
        if index <= len(rows):
            continue
        candidate_path = output / f"candidate_{index:04d}_state.pt"
        candidate = fit_candidate(adapt, frames, features, params, settings["epochs"],
                                  settings["patience"], settings["metric"],
                                  classifier_seed(config, manifest["fold"]), config["workers"],
                                  progress_path=candidate_path)
        rows.append(dict(grid_index=index, **params, val_score=candidate["val_score"],
                         best_epoch=candidate["best_epoch"], epochs_trained=candidate["epochs_trained"]))
        if winner is None or candidate["val_score"] > winner["val_score"]:
            winner = candidate
            winner["grid_index"] = index
            save_weights(output / "best_model.pt", checkpoint(winner, adapt, name, manifest, scaler, config))
            pd.DataFrame(winner["history"]).to_csv(output / "best_history.csv", index=False)
        pd.DataFrame(rows).to_csv(output / "validation_grid.csv", index=False)
        save_progress(progress_path, progress_identity, winner=winner, rows=rows)
        candidate_path.unlink(missing_ok=True)
        print(f"Classifier fold {manifest['fold']} {name} grid {index}/{len(candidates)}: "
              f"validation {settings['metric']}={candidate['val_score']:.4f}", flush=True)
    # Repair exports if interruption occurred between winner export and grid commit.
    save_weights(output / "best_model.pt", checkpoint(winner, adapt, name, manifest, scaler, config))
    pd.DataFrame(winner["history"]).to_csv(output / "best_history.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "validation_grid.csv", index=False)
    model = adapt.factory(winner["params"]).to(device)
    model.load_state_dict(winner["state"])
    test = make_loader(adapt, frames["test"], features, winner["params"]["batch_size"], config["workers"])
    _, metrics, labels, probabilities = run_epoch(model, test, device)
    result = dict(model=name, fold=manifest["fold"], val_score=winner["val_score"],
                  **device_metadata(config, "classifier", name),
                  best_epoch=winner["best_epoch"], best_params=winner["params"],
                  grid_index=winner["grid_index"], selection_metric=settings["metric"],
                  architecture=adapt.architecture, classifier_fit="train",
                  training_procedure=settings.get("procedure", "validation_only"), seed=classifier_seed(config, manifest["fold"]), selection_mode="validation",
                  **{f"test_{key}": value for key, value in metrics.items()})
    save_evaluation(output, result, frames["test"], labels, probabilities, manifest)
    complete(output, dict(fold=manifest["fold"], model=name), ["best_model.pt", "best_history.csv",
             "validation_grid.csv", "results.json", "test_predictions.csv", "fold_manifest.json"])
    progress_path.unlink(missing_ok=True)
    for path in output.glob("candidate_*_state.pt"):
        path.unlink()
    return result


def save_evaluation(output, result, test, labels, probabilities, manifest):
    pd.DataFrame(dict(SubjectID=test.SubjectID, MI_Label=labels.astype(int),
                      probability=probabilities, prediction=(probabilities > .5).astype(int))).to_csv(
                          output / "test_predictions.csv", index=False)
    write_json(output / "results.json", result)
    write_json(output / "fold_manifest.json", manifest)


def train_rocket(name, subjects, frames, features, scaler, manifest, config, output, device):
    """Reuse existing Rocket fitting helpers, retaining the train-fitted winner."""
    from train_time_series import rocket_training as rocket
    module = importlib.import_module(f"train_time_series.{name}")
    settings = dict(vars(module), DEVICE=device)
    factory = module.MiniRocketFeaturesPlus if name == "minirocket" else module.MultiRocketFeaturesPlus
    sequences = rocket.assemble_sequences(subjects, features, settings)
    column = manifest["split_column"]
    indices = {s: subjects.index[subjects[column] == s].tolist() for s in ("train", "val", "test")}
    grid = {k.split("__")[-1]: v for k, v in module.param_grid.items()}
    overrides = config["classifier"].get("grid_overrides", {}).get(name, {})
    if set(overrides) - set(grid):
        raise ValueError(f"Unknown Rocket grid overrides: {set(overrides) - set(grid)}")
    grid.update(overrides)
    grid = list(ParameterGrid(grid))
    limit = config["classifier"].get("max_grid_candidates")
    if limit is not None:
        grid = grid[:limit]
    if not grid:
        raise ValueError("Empty Rocket grid")
    output.mkdir(parents=True, exist_ok=True)
    winner, rows = None, []
    metric = config["classifier"]["metric"]
    seed = classifier_seed(config, manifest["fold"])
    progress_path = output / "selection_state.pt"
    progress_identity = dict(model=name, manifest=manifest, grid=grid, training_device=str(device),
                             procedure=config["classifier"].get("procedure"), metric=metric, seed=seed)
    saved = load_progress(progress_path, progress_identity)
    if saved is not None:
        winner, rows = saved["winner"], saved["rows"]
        for extractor in winner["extractors"]:
            extractor.to(device)

    def export(candidate):
        return dict(model_name=name, fold=manifest["fold"], fold_manifest=manifest,
                    **device_metadata(config, "classifier", name),
                    feature_definition=feature_definition(),
                    pipeline=candidate["pipeline"],
                    extractor_a2c_state_dict=cpu_state(candidate["extractors"][0]),
                    extractor_a4c_state_dict=cpu_state(candidate["extractors"][1]), scaler=scaler,
                    extractor_config=dict(c_in=module.NUM_FEATURES,
                                          num_features=candidate["params"]["num_kernels"]),
                    **candidate["lengths"], best_params=candidate["params"],
                    val_score=candidate["val_score"], seed=seed,
                    classifier_fit="train", extractor_fit="train",
                    training_procedure=config["classifier"].get("procedure", "validation_only"), selection_mode="validation",
                    selection_metric=metric, classification_threshold=0.5)

    for index, params in enumerate(grid, 1):
        if index <= len(rows):
            continue
        minimum = 336 if name == "multirocket" else 84
        if params["num_kernels"] < minimum:
            raise ValueError(f"{name} requires num_kernels >= {minimum}")
        X, extractors, lengths = rocket.fit_rocket(settings, factory, sequences, indices["train"], params, seed)
        pipeline = rocket.make_pipeline(params, seed)
        pipeline.fit(X, subjects.MI_Label.iloc[indices["train"]])
        X_val = rocket.transform_rocket(settings, sequences, indices["val"], params, extractors, lengths)
        probabilities = pipeline.predict_proba(X_val)[:, 1]
        score = module.calculate_metrics(subjects.MI_Label.iloc[indices["val"]].to_numpy(), probabilities)[metric]
        if not np.isfinite(score):
            raise ValueError("Non-finite Rocket validation metric")
        rows.append(dict(grid_index=index, **params, val_score=float(score)))
        if winner is None or score > winner["val_score"]:
            winner = dict(val_score=float(score), pipeline=pipeline, extractors=extractors,
                          lengths=lengths, params=params, grid_index=index)
            save_weights(output / "best_model.pt", export(winner))
        pd.DataFrame(rows).to_csv(output / "validation_grid.csv", index=False)
        save_progress(progress_path, progress_identity, winner=winner, rows=rows)
        print(f"Rocket fold {manifest['fold']} {name} grid {index}/{len(grid)}: val {score:.4f}", flush=True)
    save_weights(output / "best_model.pt", export(winner))
    pd.DataFrame(rows).to_csv(output / "validation_grid.csv", index=False)
    X_test = rocket.transform_rocket(settings, sequences, indices["test"], winner["params"],
                                     winner["extractors"], winner["lengths"])
    probabilities = winner["pipeline"].predict_proba(X_test)[:, 1]
    labels = subjects.MI_Label.iloc[indices["test"]].to_numpy()
    metrics = module.calculate_metrics(labels, probabilities)
    result = dict(model=name, fold=manifest["fold"], val_score=winner["val_score"],
                  **device_metadata(config, "classifier", name),
                  best_params=winner["params"], grid_index=winner["grid_index"],
                  selection_metric=metric, classifier_fit="train",
                  training_procedure=config["classifier"].get("procedure", "validation_only"), seed=seed, selection_mode="validation",
                  **{f"test_{key}": value for key, value in metrics.items()})
    save_evaluation(output, result, frames["test"], labels, probabilities, manifest)
    complete(output, dict(fold=manifest["fold"], model=name), ["best_model.pt", "validation_grid.csv",
             "results.json", "test_predictions.csv", "fold_manifest.json"])
    progress_path.unlink(missing_ok=True)
    return result
