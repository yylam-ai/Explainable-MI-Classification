"""Execute and reuse detector, feature, NAS and classifier units within a run."""
import json
import pickle
import torch
from common import VIEWS, file_digest, fold_identity, split_fold_frames, write_json
from progress import is_complete
from feature_geometry import require_current_definition
from devices import training_device

SEARCH_MODELS = {
    "nasgnn": "gnn", "nasgnn_mean_pool": "gnn",
}


def required_searches(config):
    return {name: kind for name, kind in SEARCH_MODELS.items() if name in config["models"]}


def require_complete(path, stage, **identity):
    if not is_complete(path, **identity):
        raise ValueError(f"Missing completed {stage} output: {path}. "
                         f"Run --stage {stage} --resume <run_directory> first, or use --stage all.")


def features_complete(location, fold):
    if not is_complete(location, fold=fold):
        return False
    require_current_definition(json.loads((location / "fold_manifest.json").read_text()),
                               json.loads((location / "scaler.json").read_text()))
    return True


def validate_prerequisites(output, folds, config, stage):
    for fold in folds:
        folder = output / f"fold_{fold}"
        if stage == "features":
            for view in VIEWS:
                require_complete(folder / "detectors" / view, "detector", fold=fold, view=view)
        if stage in ("nas", "classifier"):
            require_complete(folder / "features", "detector", fold=fold)
        if stage == "classifier":
            for kind in required_searches(config).values():
                require_complete(folder / "nas" / kind, "nas", fold=fold, kind=kind)


def load_features(folder, identity):
    location = folder / "features"
    require_complete(location, "detector", fold=identity["fold"])
    manifest = json.loads((location / "fold_manifest.json").read_text())
    scaler = json.loads((location / "scaler.json").read_text())
    require_current_definition(manifest, scaler)
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Feature fold/split identity changed: {location}")
    for view in VIEWS:
        path = folder / "detectors" / view / "best_model.pt"
        if file_digest(path) != manifest["detector_weights"][view]["sha256"]:
            raise ValueError(f"Feature detector weights changed: {path}")
    with (location / "scaled_features.pkl").open("rb") as stream:
        features = pickle.load(stream)
    return features, scaler, manifest


def generate_features(folder, subjects, catalog, frames, identity, config, device):
    from detector import make_detector, predict
    from features import save_features
    location = folder / "features"
    if features_complete(location, identity["fold"]):
        print(f"Fold {identity['fold']} features already complete; reusing", flush=True)
        return
    predictions, weights = {}, {}
    for view in VIEWS:
        detector_dir = folder / "detectors" / view
        require_complete(detector_dir, "detector", fold=identity["fold"], view=view)
        weights[view] = detector_dir / "best_model.pt"
        saved = torch.load(weights[view], map_location="cpu", weights_only=True)
        if saved["fold_manifest"] != identity or saved["view"] != view:
            raise ValueError(f"Detector identity changed: {weights[view]}")
        model = make_detector(saved["input_settings"], device, initialize=False)
        model.load_state_dict(saved["model_state_dict"])
        predictions[view] = predict(model, catalog[view], subjects.SubjectID.tolist(), config, device)
        del model
    save_features(predictions, frames, identity, location, weights)


def execute_fold(fold, subjects, catalog, config, output, device, stage="all", on_update=None):
    from detector import train_detector
    from nas import search
    from classifiers import train_neural, train_rocket
    folder = output / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    identity = fold_identity(subjects, fold, output / "splits.csv")
    frames = split_fold_frames(subjects, fold)
    detector_device = training_device(config, "detector")
    manifest_path = folder / "fold_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != identity:
            raise ValueError(f"Fold identity changed: {manifest_path}")
    else:
        write_json(manifest_path, identity)

    def updated():
        update_status(output, config)
        if on_update is not None:
            on_update()

    if stage in ("all", "detector"):
        for view in VIEWS:
            location = folder / "detectors" / view
            if is_complete(location, fold=fold, view=view):
                print(f"Fold {fold} detector {view} already complete; skipping", flush=True)
                continue
            print(f"Fold {fold} detector {view}: device={detector_device}", flush=True)
            model, _ = train_detector(catalog[view], frames, identity, config, view, location, detector_device)
            del model
            updated()
    if stage in ("all", "detector", "features"):
        generate_features(folder, subjects, catalog, frames, identity, config, detector_device)
        updated()
    if stage in ("detector", "features"):
        return
    features, scaler, manifest = load_features(folder, identity)
    searches = required_searches(config)
    if stage in ("all", "nas"):
        for kind in sorted(set(searches.values())):
            location = folder / "nas" / kind
            if is_complete(location, fold=fold, kind=kind):
                print(f"Fold {fold} NAS {kind} already complete; skipping", flush=True)
                continue
            search_device = training_device(config, "nas", kind)
            print(f"Fold {fold} NAS {kind}: device={search_device}", flush=True)
            search(kind, frames, features, scaler, manifest, config, location, search_device)
            updated()
    if stage == "nas":
        return
    architectures = {}
    for name, kind in searches.items():
        location = folder / "nas" / kind
        require_complete(location, "nas", fold=fold, kind=kind)
        if json.loads((location / "fold_manifest.json").read_text()) != manifest:
            raise ValueError(f"NAS feature identity changed: {location}")
        architecture = json.loads((location / "best_architecture.json").read_text())
        if architecture.get("fold") != fold or not architecture.get("net"):
            raise ValueError(f"NAS architecture fold/definition changed: {location}")
        architectures[name] = architecture["net"]
    for name in config["models"]:
        location = folder / "classifiers" / name
        if is_complete(location, fold=fold, model=name):
            print(f"Fold {fold} classifier {name} already complete; skipping", flush=True)
            continue
        classifier_device = training_device(config, "classifier", name)
        print(f"Fold {fold} classifier {name}: device={classifier_device}", flush=True)
        if name in ("minirocket", "multirocket"):
            train_rocket(name, subjects, frames, features, scaler, manifest, config, location, classifier_device)
        else:
            train_neural(name, frames, features, scaler, manifest, config, location, classifier_device,
                         architectures.get(name))
        updated()


def update_status(output, config):
    folds, completed = {}, []
    for fold in range(1, 6):
        folder = output / f"fold_{fold}"
        if not folder.exists():
            continue
        state = dict(
            detectors={view: is_complete(folder / "detectors" / view, fold=fold, view=view) for view in VIEWS},
            features=features_complete(folder / "features", fold),
            nas={kind: is_complete(folder / "nas" / kind, fold=fold, kind=kind)
                 for kind in required_searches(config).values()},
            classifiers={name: is_complete(folder / "classifiers" / name, fold=fold, model=name)
                         for name in config["models"]})
        folds[str(fold)] = state
        if all(state["detectors"].values()) and state["features"] and all(state["nas"].values()) and all(state["classifiers"].values()):
            completed.append(fold)
            write_json(folder / "completion.json", dict(fold=fold, models=config["models"],
                       input_csv_sha256=file_digest(output / "splits.csv")))
    write_json(output / "progress.json", dict(folds=folds))
    write_json(output / "completion.json", dict(completed_folds=completed,
               all_five_complete=len(completed) == 5, protocol="saved_repeated_subject_holdout"))
    return completed
