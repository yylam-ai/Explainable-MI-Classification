#!/usr/bin/env python3
"""Predict registered paired-view subjects using frozen fold checkpoints.

Default inputs are the run's verified feature cache. --from-videos reruns frozen
detectors, contour reconstruction and feature extraction on the processed videos.
No model/scaler fitting or test-based selection is performed.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch

from common import MODELS, PART_KEYS, VIEWS, file_digest, fold_identity, load_config, split_fold_frames, write_json
import classifiers as training
from paths import load_catalog
from progress import is_complete
from stages import load_features

def restore(run, fold, name, manifest):
    folder = run / f'fold_{fold}/classifiers' / name
    if not is_complete(folder, fold=fold, model=name):
        raise ValueError(f'Classifier is not complete: {folder}')
    saved = torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=False)
    if saved.get('fold') != fold or saved.get('fold_manifest') != manifest:
        raise ValueError('Classifier checkpoint does not match the requested fold features')
    return saved, folder


def scale(raw, scaler):
    if scaler is None:
        return raw
    mean, divisor = np.asarray(scaler['mean']), np.asarray(scaler['scale'])
    return {view: {sid: {part: (values - mean) / divisor for part, values in parts.items()}
                   for sid, parts in subjects.items()} for view, subjects in raw.items()}


def predict_rocket(name, saved, subjects, raw, device):
    import importlib
    from train_time_series import rocket_training as rocket
    module = importlib.import_module('train_time_series.' + name)
    settings = dict(vars(module), DEVICE=device)
    data = scale(raw, saved.get('scaler'))
    sequences = rocket.assemble_sequences(subjects, data, settings)
    factory = module.MiniRocketFeaturesPlus if name == 'minirocket' else module.MultiRocketFeaturesPlus
    extractors = []
    lengths = {f'max_len_{view.lower()}': saved[f'max_len_{view.lower()}'] for view in VIEWS}
    for view in VIEWS:
        key = view.lower()
        extractor = factory(seq_len=lengths[f'max_len_{key}'], **saved['extractor_config']).to(device)
        extractor.load_state_dict(saved[f'extractor_{key}_state_dict'], strict=True)
        extractor.eval()
        extractors.append(extractor)
    features = rocket.transform_rocket(settings, sequences, list(range(len(subjects))),
        saved['best_params'], extractors, lengths)
    return saved['pipeline'].predict_proba(features)[:, 1]


def predict_neural(name, saved, subjects, raw, device):
    features = scale(raw, saved.get('scaler'))
    adapt = training.adapter(name, device, saved.get('architecture'))
    model = adapt.factory(saved['best_params']).to(device)
    if adapt.config(saved['best_params']) != saved['model_config']:
        raise ValueError('Checkpoint model configuration differs from its architecture/parameters')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    loader = training.make_loader(adapt, subjects, features, saved['best_params']['batch_size'])
    _, _, _, probabilities = training.run_epoch(model, loader, device)
    return probabilities


def regenerate(run, fold, subjects, device):
    from detector import make_detector, predict
    from features import build_features
    catalog = load_catalog(run)
    predictions = {}
    for view in VIEWS:
        selected = {sid: catalog[view][sid] for sid in subjects.SubjectID}
        for item in selected.values():
            if file_digest(item['video']) != item['video_sha256']:
                raise ValueError('Processed inference video differs from the saved catalog')
        path = run / f'fold_{fold}/detectors/{view}/best_model.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        detector = make_detector(saved['input_settings'], device, initialize=False)
        detector.load_state_dict(saved['model_state_dict'], strict=True)
        predictions[view] = predict(detector, selected, subjects.SubjectID.tolist(),
                                    dict(detector=saved['input_settings'], workers=0), device)
    raw, _ = build_features(predictions)
    return raw


def infer(run, fold, names, subjects=None, split='test', from_videos=False, device='auto', verify=False):
    run = Path(run).resolve()
    table = pd.read_csv(run / 'splits.csv', dtype={'SubjectID': str})
    frames = split_fold_frames(table, fold)
    selected = table if split == 'all' else frames[split]
    if subjects:
        if len(set(subjects)) != len(subjects) or not set(subjects) <= set(selected.SubjectID):
            raise ValueError('Requested subjects must be unique and present in the requested split')
        selected = selected[selected.SubjectID.isin(subjects)]
    selected = selected.reset_index(drop=True)
    identity = fold_identity(table, fold, run / 'splits.csv')
    _, scaler, manifest = load_features(run / f'fold_{fold}', identity)
    requested_device = device
    def resolve_device(saved):
        if requested_device != 'auto':
            return torch.device(requested_device)
        trained = str(saved.get('training_device', 'cpu'))
        available = (trained.startswith('cuda') and torch.cuda.is_available()) or (trained == 'mps' and torch.backends.mps.is_available()) or trained == 'cpu'
        return torch.device(trained if available else 'cpu')
    # Frozen detectors can run on CPU when the original accelerator is unavailable.
    detector_device = torch.device(requested_device if requested_device != 'auto' else 'cpu')
    if from_videos:
        raw = regenerate(run, fold, selected, detector_device)
    else:
        with (run / f'fold_{fold}/features/temporal_geometric_part_features.pkl').open('rb') as stream:
            raw = pickle.load(stream)
    rows, sources = [], {}
    for name in names:
        saved, folder = restore(run, fold, name, manifest)
        device = resolve_device(saved)
        trained_device = str(saved.get('training_device', 'cpu'))
        if name in ('minirocket', 'multirocket') and str(device) != trained_device:
            if requested_device == 'auto':
                raise ValueError(f'{name} was fitted on {trained_device}, which is unavailable. '
                                 'Use that backend for reproduction, or explicitly pass --device cpu '
                                 'to compute cross-device predictions, which may differ substantially.')
            print(f'{name}: computing on {device}; checkpoint was fitted on {trained_device}. '
                  'Rocket probabilities may differ across these devices.', flush=True)
        if saved.get('scaler') is not None and saved['scaler'] != scaler:
            raise ValueError('Checkpoint scaler differs from this fold\'s saved scaler')
        probability = (predict_rocket(name, saved, selected, raw, device) if name in ('minirocket', 'multirocket')
                       else predict_neural(name, saved, selected, raw, device))
        threshold = float(saved.get('classification_threshold', .5))
        if not np.isfinite(probability).all():
            raise ValueError('Inference produced nonfinite probabilities')
        output = pd.DataFrame(dict(SubjectID=selected.SubjectID, MI_Label=selected.MI_Label,
            probability=probability, prediction=(probability > threshold).astype(int), model=name, fold=fold))
        if verify:
            expected = pd.read_csv(folder / 'test_predictions.csv').set_index('SubjectID')
            if not set(selected.SubjectID) <= set(expected.index):
                raise ValueError('--verify requires subjects with saved test predictions')
            np.testing.assert_allclose(probability, expected.loc[selected.SubjectID].probability, atol=1e-6, rtol=1e-6, err_msg=f"{name}: saved test probability mismatch")
            np.testing.assert_array_equal(output.prediction, expected.loc[selected.SubjectID].prediction)
        sources[name] = dict(checkpoint=str(folder / 'best_model.pt'), sha256=file_digest(folder / 'best_model.pt'),
                             selection_mode=saved.get('selection_mode'), threshold=threshold,
                             training_device=saved.get('training_device'), inference_device=str(device))
        rows.append(output)
    return pd.concat(rows, ignore_index=True), dict(fold=fold, split=split, subjects=selected.SubjectID.tolist(),
        input_mode='frozen_detector_predictions_from_processed_videos' if from_videos else 'verified_run_feature_cache',
        checkpoints=sources, requested_device=requested_device,
        detector_device=str(detector_device) if from_videos else None, verified_against_saved_test_predictions=verify,
        classifier_training=False, scaler_fitting=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=['nasgnn'])
    parser.add_argument('--subjects', nargs='+')
    parser.add_argument('--split', choices=('train', 'val', 'test', 'all'), default='test')
    parser.add_argument('--from-videos', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.threads < 1 or len(set(args.models)) != len(args.models):
        parser.error('threads must be positive and model names must be unique')
    previous = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    try:
        table, manifest = infer(args.run, args.fold, args.models, args.subjects, args.split,
                               args.from_videos, args.device, args.verify)
    finally:
        torch.set_num_threads(previous)
    destination = args.output or args.run / 'inference' / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    destination.mkdir(parents=True, exist_ok=False)
    table.to_csv(destination / 'predictions.csv', index=False)
    write_json(destination / 'manifest.json', manifest)
    print(table.to_string(index=False))
    print(f'Saved inference: {destination.resolve()}')
    return table


if __name__ == '__main__':
    main()
