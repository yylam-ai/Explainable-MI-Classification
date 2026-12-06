"""Full-model temporal and spatial XAI, following rerun's nasgnn_predict helpers.

Only explanation masks are optimized. Checkpoints, scalers and classifier weights
remain frozen; all data and images belong to the requested complete-pipeline run.
"""
import json
from paths import load_catalog
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import HERE, ROOT, PART_KEYS, VIEWS, file_digest, fold_identity, seed_all, split_fold_frames, write_json
from feature_geometry import calculate_part_level_features_for_cycle
from inputs import read_cycle
from progress import complete, is_complete
from stages import load_features
from train_time_series.nasgnn import DynamicSpatioTemporalGNN, EchoCycleDataset, parse_model_state_string

SETTINGS = dict(epochs=200, lr=.01, seed=11, node_feat_size=1., node_feat_ent=.1)


class FullModelFrameWrapper(nn.Module):
    """Replace one selected input frame; retain both complete temporal streams."""
    def __init__(self, model, cycles, view, frame):
        super().__init__()
        self.model, self.cycles, self.view, self.frame = model, cycles, view, frame
        self.eval()

    def forward(self, x, edge_index):
        cycles = [list(c) for c in self.cycles]
        graph = cycles[self.view][self.frame].clone()
        graph.x, graph.edge_index = x, edge_index
        cycles[self.view][self.frame] = graph
        return self.model([cycles[0]], [cycles[1]]).reshape(1)


def temporal_importance(model, cycles):
    """Equation 11: sum(abs(input * gradient of full MI logit)), per frame."""
    model.eval()
    cycles = [[g.clone() for g in c] for c in cycles]
    for cycle in cycles:
        if not cycle:
            raise ValueError('Both views must contain a nonempty cardiac cycle')
        for graph in cycle:
            graph.x = graph.x.detach().requires_grad_(True)
    logit = model([cycles[0]], [cycles[1]]).reshape(1)
    inputs = [g.x for cycle in cycles for g in cycle]
    grads = torch.autograd.grad(logit.sum(), inputs)
    scores = np.asarray([(g * x).abs().sum().detach().item() for g, x in zip(grads, inputs)])
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite temporal attribution')
    return [scores[:len(cycles[0])], scores[len(cycles[0]):]]


def check_spatial_wrapper(wrapper, graph, original_logit):
    """Same unmasked/partial-mask value and gradient checks as the rerun XAI."""
    torch.testing.assert_close(wrapper(graph.x, graph.edge_index), original_logit.reshape(1), atol=1e-5, rtol=1e-5)
    x = (graph.x.detach() * .5).requires_grad_(True)
    actual = wrapper(x, graph.edge_index)
    cycles = [[g.clone() for g in c] for c in wrapper.cycles]
    cycles[wrapper.view][wrapper.frame].x = x
    expected = wrapper.model([cycles[0]], [cycles[1]]).reshape(1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    ga, = torch.autograd.grad(actual.sum(), x)
    gb, = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(ga, gb, atol=1e-5, rtol=1e-4)
    if not torch.isfinite(ga).all():
        raise ValueError('Nonfinite spatial explanation gradient')
    return dict(unmasked_logit=float(original_logit.item()), partial_mask_logit=float(actual.item()),
                gradient_max_error=float((ga - gb).abs().max()))


def verify_predictions(model, test, features, path):
    expected = pd.read_csv(path, dtype={'SubjectID': str}).sort_values('SubjectID').reset_index(drop=True)
    test = test.sort_values('SubjectID').reset_index(drop=True)
    if expected.SubjectID.tolist() != test.SubjectID.tolist():
        raise ValueError('Saved test-prediction subjects differ from the checkpoint partition')
    np.testing.assert_array_equal(expected.MI_Label, test.MI_Label)
    probabilities = []
    with torch.no_grad():
        dataset = EchoCycleDataset(test, features)
        for i in range(len(dataset)):
            first, second, _ = dataset[i]
            probabilities.append(torch.sigmoid(model([first], [second])).item())
    np.testing.assert_allclose(probabilities, expected.probability, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(probabilities) > .5, expected.prediction.astype(bool))
    return dict(test_subjects=len(test), saved_predictions_matched=True,
        max_probability_error=float(np.max(np.abs(np.asarray(probabilities) - expected.probability))),
        prediction_source=str(path.resolve()), prediction_sha256=file_digest(path))


def load_context(output, fold, name='nasgnn'):
    """Read-only validation of actual artifacts; no retraining or scaler refitting.

    Updated XAI code may inspect an older run. Whole-training-source hash checks
    are unnecessary here: verify the frozen model against every saved test score.
    """
    output = Path(output).resolve()
    subjects = pd.read_csv(output / 'splits.csv', dtype={'SubjectID': str})
    frames = split_fold_frames(subjects, fold)
    folder = output / f'fold_{fold}'
    identity = fold_identity(subjects, fold, output / 'splits.csv')
    features, scaler, manifest = load_features(folder, identity)
    classifier = folder / 'classifiers' / name
    if not is_complete(classifier, fold=fold, model=name):
        raise ValueError(f'Complete the requested NAS-GNN classifier first: {classifier}')
    checkpoint = classifier / 'best_model.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved.get('fold') != fold or saved.get('fold_manifest') != manifest:
        raise ValueError('Checkpoint fold/feature manifest differs from this run')
    if saved.get('scaler') != scaler:
        raise ValueError('Checkpoint scaler differs from the saved training-fitted scaler')
    if scaler.get('fit_subjects') != frames['train'].SubjectID.tolist():
        raise ValueError('XAI requires training-only fitted preprocessing')
    if saved.get('num_node_features') != 27 or not saved['best_params'].get('use_scaler'):
        raise ValueError('XAI requires the paper\'s scaled 27-channel representation')
    if float(saved.get('classification_threshold', .5)) != .5:
        raise ValueError('XAI requires the fixed 0.5 decision threshold')
    config = parse_model_state_string(saved['architecture'])
    config.setdefault('gnn2_type', 'none')
    config.setdefault('gnn2_dim', 0)
    if config != saved['model_config']:
        raise ValueError('Checkpoint architecture and saved model configuration differ')
    model = DynamicSpatioTemporalGNN(27, config)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    feature_dir = folder / 'features'
    with (feature_dir / 'temporal_geometric_part_features.pkl').open('rb') as stream:
        raw = pickle.load(stream)
    # Verify the inference tensors use exactly the checkpoint scaler, without fitting.
    for view in VIEWS:
        for sid in subjects.SubjectID:
            for part in PART_KEYS:
                values = (raw[view][sid][part] - np.asarray(scaler['mean'])) / np.asarray(scaler['scale'])
                np.testing.assert_allclose(values, features[view][sid][part], rtol=1e-7, atol=1e-7)
    verification = verify_predictions(model, frames['test'], features, classifier / 'test_predictions.csv')
    with (feature_dir / 'segmented_keypoints.pkl').open('rb') as stream:
        segmented = pickle.load(stream)
    catalog = load_catalog(output)
    paths = dict(checkpoint=checkpoint, predictions=classifier / 'test_predictions.csv',
        splits=output / 'splits.csv', input_catalog=output / 'input_catalog.json',
        raw_features=feature_dir / 'temporal_geometric_part_features.pkl',
        scaled_features=feature_dir / 'scaled_features.pkl', scaler=feature_dir / 'scaler.json',
        segmented=feature_dir / 'segmented_keypoints.pkl', xai_source=Path(__file__),
        model_source=ROOT / 'train_time_series/nasgnn.py')
    sources = {key: dict(path=str(path.resolve()), sha256=file_digest(path)) for key, path in paths.items()}
    return SimpleNamespace(output=output, fold=fold, name=name, frames=frames, features=features,
        raw=raw, scaler=scaler, manifest=manifest, saved=saved, model=model, segmented=segmented,
        catalog=catalog, sources=sources, verification=verification)


def validate_frame_features(context, subject):
    """Rebuild all cycle features from plotted contours; retain both frame number systems."""
    mappings, images = {}, {}
    for view in VIEWS:
        item = context.catalog[view][subject]
        video = Path(item['video'])
        if file_digest(video) != item['video_sha256']:
            raise ValueError(f'Processed video changed: {video}')
        images[view] = read_cycle(str(video))
        parts = context.segmented[view][subject]
        indices = sorted(parts)
        if indices != list(range(len(images[view]))):
            raise ValueError(f'{view}: segmented frames do not match the processed cycle')
        if item['source_end'] - item['source_start'] + 1 != len(indices):
            raise ValueError(f'{view}: source cycle endpoints differ from processed frames')
        rebuilt = calculate_part_level_features_for_cycle([parts[i] for i in indices])
        for part in PART_KEYS:
            np.testing.assert_allclose(rebuilt[part], context.raw[view][subject][part], rtol=1e-6, atol=1e-7,
                err_msg=f'{view}/{subject}: contour reconstruction differs from model features')
        base = item.get('source_index_base', 1)
        if base not in (0, 1):
            raise ValueError('Source frame index base must be 0 or 1')
        mappings[view] = dict(processed_cycle_indices=indices, source_index_base=base,
            source_one_based_frame_indices=[item['source_start'] + i + 1 - base for i in indices],
            source_zero_based_frame_indices=[item['source_start'] + i - base for i in indices],
            video=dict(path=str(video.resolve()), sha256=file_digest(video)))
    return mappings, images


def render_overlay(image, parts, scores, destination, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    low, high = float(np.min(scores)), float(np.max(scores))
    normalized = (scores - low) / (high - low + 1e-6)
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.imshow(image, cmap='gray')
    for part, value in zip(PART_KEYS, normalized):
        points = np.asarray(parts[part])
        axis.plot(points[:, 0], points[:, 1], color=plt.cm.viridis(value), linewidth=1.5 + 4 * value)
    for part in ('left_part_1', 'right_part_1'):
        points = np.asarray(parts[part])
        axis.plot(points[:, 0], points[:, 1], color='gray', linewidth=1, linestyle='--')
    figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(low, high + 1e-6), cmap='viridis'), ax=axis,
                   label='Segment importance (sum of feature masks)')
    # Keep the image extent fixed when a detector predicts points outside it.
    axis.set_xlim(-.5, image.shape[1] - .5)
    axis.set_ylim(image.shape[0] - .5, -.5)
    axis.set_title(title)
    axis.axis('off')
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def explain_subject(context, subject, output_root=None, epochs=200, lr=.01, seed=11):
    from torch_geometric.explain import Explainer, GNNExplainer
    import torch_geometric
    if epochs < 1 or not np.isfinite(lr) or lr <= 0 or seed < 0 or seed >= 2**32:
        raise ValueError('XAI epochs/lr must be positive and seed must be in [0, 2**32)')
    row = context.frames['test'][context.frames['test'].SubjectID == subject].reset_index(drop=True)
    if len(row) != 1:
        raise ValueError('XAI requires a held-out test subject in the requested run')
    mappings, images = validate_frame_features(context, subject)
    root = Path(output_root) if output_root is not None else context.output / 'paper_analysis/xai'
    destination = root / f'fold_{context.fold}' / subject
    settings = dict(SETTINGS, epochs=epochs, lr=lr, seed=seed)
    identity = dict(fold=context.fold, subject=subject, model=context.name, settings=settings,
        sources=context.sources, frame_mappings=mappings)
    if is_complete(destination, identity=identity):
        return json.loads((destination / 'manifest.json').read_text())
    marker = destination / 'identity.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError('Existing XAI artifacts have different inputs/settings; choose another --output directory')
    if destination.exists() and not marker.exists() and any(destination.iterdir()):
        raise ValueError('Existing XAI outputs lack the new verification record; choose another --output directory')
    destination.mkdir(parents=True, exist_ok=True)
    write_json(marker, identity)
    model = context.model
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    first, second, label = EchoCycleDataset(row, context.features)[0]
    cycles = (first, second)
    scores = temporal_importance(model, cycles)
    with torch.no_grad():
        logit = model([first], [second]).reshape(1)
        probability = float(torch.sigmoid(logit).item())
    truth, prediction = int(label), int(probability > .5)
    category = {(1, 1): 'TruePositive', (1, 0): 'FalseNegative', (0, 1): 'FalsePositive', (0, 0): 'TrueNegative'}[(truth, prediction)]
    files, records, temporal_rows, spatial_rows = ['identity.json'], [], [], []
    for view, name in enumerate(VIEWS):
        frame = int(scores[view].argmax())
        graph = cycles[view][frame]
        wrapper = FullModelFrameWrapper(model, cycles, view, frame)
        checks = check_spatial_wrapper(wrapper, graph, logit)
        seed_all(seed)
        algorithm = GNNExplainer(epochs=epochs, lr=lr, node_feat_size=1., node_feat_ent=.1)
        explainer = Explainer(model=wrapper, algorithm=algorithm, explanation_type='model',
            node_mask_type='attributes', edge_mask_type=None,
            model_config=dict(mode='binary_classification', task_level='graph', return_type='raw'))
        explanation = explainer(graph.x, graph.edge_index)
        mask = explanation.node_mask.detach().cpu().numpy()
        if mask.shape != (6, 27) or not np.isfinite(mask).all() or np.any((mask < 0) | (mask > 1)):
            raise ValueError('Expected a finite 6 x 27 spatial mask within [0,1]')
        importance = mask.sum(1)
        mapping = mappings[name]
        original = mapping['source_one_based_frame_indices'][frame]
        np.savez_compressed(destination / f'{name}_masks.npz', node_feature_mask=mask, node_mask=mask,
            temporal_importance=scores[view], segment_importance=importance, selected_cycle_frame=frame,
            processed_cycle_indices=mapping['processed_cycle_indices'],
            source_one_based_frame_indices=mapping['source_one_based_frame_indices'],
            source_zero_based_frame_indices=mapping['source_zero_based_frame_indices'])
        render_overlay(images[name][frame], context.segmented[name][subject][frame], importance,
            destination / f'{name}_overlay.png', f'{subject} {name} | {category} test\nCycle {frame} | source frame {original} (one-based)')
        temporal_rows.extend(dict(view=name, cycle_index=i, source_one_based_frame=mapping['source_one_based_frame_indices'][i],
            source_zero_based_frame=mapping['source_zero_based_frame_indices'][i], importance=float(score))
            for i, score in enumerate(scores[view]))
        spatial_rows.extend(dict(view=name, node=n, part_key=PART_KEYS[n], feature=f, mask=float(mask[n, f]))
                            for n in range(6) for f in range(27))
        records.append(dict(view=name, selected_cycle_frame=frame, processed_cycle_frame=frame,
            source_one_based_frame=original, source_zero_based_frame=original - 1,
            wrapper_checks=checks, segment_importance=importance.tolist(),
            figure=f'{name}_overlay.png', masks=f'{name}_masks.npz'))
        files.extend([f'{name}_masks.npz', f'{name}_overlay.png'])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    pd.DataFrame(temporal_rows).to_csv(destination / 'temporal_scores.csv', index=False)
    pd.DataFrame(spatial_rows).to_csv(destination / 'spatial_masks.csv', index=False)
    manifest = dict(fold=context.fold, paper_run=context.fold - 1, subject=subject, held_out=True,
        model=context.name, checkpoint_sha256=context.sources['checkpoint']['sha256'],
        architecture=context.saved['architecture'], model_config=context.saved['model_config'],
        checkpoint_selection_mode=context.saved.get('selection_mode'),
        checkpoint_selection_metric=context.saved.get('selection_metric'),
        probability=probability, mi_logit=float(logit.item()), truth=truth, prediction=prediction,
        result_type=category + '_test', classification_threshold=.5, **settings,
        temporal='sum(abs(input * gradient of full MI logit)), independently select argmax in each view',
        spatial='full-model GNNExplainer; selected-frame feature mask; fixed edges and other frames/views',
        objective='BCE with logits against original predicted class plus feature-mask size/entropy penalties',
        regularization=dict(algorithm.coeffs), baseline='zero in model-input space',
        summary_features='masked as supplied inputs, not recomputed', classifier_weights_unchanged=True,
        scaler_source='saved checkpoint statistics; no refitting', prediction_verification=context.verification,
        frame_mapping_verified_against_raw_features=True, sources=context.sources, frame_mappings=mappings,
        torch_version=torch.__version__, torch_geometric_version=torch_geometric.__version__, device='cpu',
        matches_paper_xai_settings=settings == SETTINGS and torch_geometric.__version__ == '2.6.1', frames=records)
    write_json(destination / 'manifest.json', manifest)
    complete(destination, dict(identity=identity), [*files, 'manifest.json', 'temporal_scores.csv', 'spatial_masks.csv'])
    return manifest


