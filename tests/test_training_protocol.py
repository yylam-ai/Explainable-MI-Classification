"""Regression checks for initialization and held-out model selection."""
import contextlib
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv
from torch_geometric.nn.dense.linear import Linear as GeometricLinear

import classifiers
from common import MODELS, load_config
from devices import CLASSIFIER_MODULES
from dpnas.lib.Models.initialization_gnn_temporal import WeightInitGNNTemporal
from progress import is_complete
from run_classifiers import SELECTED_MODELS
from stages import required_searches
from train_time_series import nasgnn, rocket_training, training


class TinyDataset(Dataset):
    def __init__(self, frame, features):
        self.df = frame

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        return torch.zeros(1), torch.zeros(1), torch.tensor(float(self.df.iloc[index].MI_Label))


class TinyModel(nn.Module):
    def __init__(self, step):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.step, self.validation_calls = step, 0


class FakeExtractor(nn.Module):
    fits = []

    def __init__(self, c_in, seq_len, num_features):
        super().__init__()
        self.register_buffer('offset', torch.zeros(c_in))

    def fit(self, tensor):
        instantaneous = tensor.reshape(len(tensor), -1, 27, tensor.shape[-1])[:, :, :9]
        self.fits.append((tuple(tensor.shape), float(instantaneous.mean())))

    def forward(self, tensor):
        return tensor.mean(dim=-1)


class FakePipeline:
    def __init__(self, C):
        self.C, self.fit_rows, self.predictions = C, [], 0

    def fit(self, X, labels):
        self.fit_rows.append(len(labels))
        return self

    def predict_proba(self, X):
        self.predictions += 1
        probabilities = np.full(len(X), .1) if self.C == 1 else np.tile([.1, .9], len(X) // 2)
        return np.column_stack([1 - probabilities, probabilities])


def fixture(root):
    ids = [f's{i}' for i in range(8)]
    subjects = pd.DataFrame(dict(SubjectID=ids, MI_Label=[0, 1] * 4,
        split_fold_0=['train'] * 4 + ['val'] * 2 + ['test'] * 2))
    subjects['split_fold_1'] = subjects.split_fold_0
    frames = {split: subjects[subjects.split_fold_0 == split].reset_index(drop=True)
              for split in ['train', 'val', 'test']}
    rng = np.random.default_rng(42)
    raw = {view: {} for view in ['A2C', 'A4C']}
    for view in raw:
        for index, sid in enumerate(ids):
            length = 12 if index < 4 else 30 if index < 6 else 40
            raw[view][sid] = {part: rng.normal(size=(length, 9)) + (index if index < 4 else 1000)
                              for part in nasgnn.PART_KEYS}
    csv, features = root / 'subjects.csv', root / 'features.pkl'
    subjects.to_csv(csv, index=False)
    features.write_bytes(pickle.dumps(raw))
    return subjects, frames, raw, csv, features


def metrics(labels=None, probabilities=None):
    return nasgnn.calculate_metrics(torch.tensor([0, 1] if labels is None else labels),
        torch.tensor([.1, .9] if probabilities is None else probabilities))


class InitializationTests(unittest.TestCase):
    def test_requested_initializer_reaches_all_graph_and_dense_projections(self):
        model = nn.ModuleList([
            GCNConv(27, 32), GATConv(27, 32, heads=4), SAGEConv(27, 32),
            GINConv(nn.Sequential(nn.Linear(27, 32), nn.ReLU(), nn.Linear(32, 32))),
            nn.Linear(32, 1)])
        projections = [m for m in model.modules() if isinstance(m, (nn.Linear, GeometricLinear))]
        initialized = []

        def sentinel(weight, **kwargs):
            self.assertEqual(kwargs['nonlinearity'], 'relu')
            initialized.append(weight.data_ptr())
            with torch.no_grad():
                weight.fill_(2.5)
            return weight

        with patch('torch.nn.init.kaiming_normal_', side_effect=sentinel):
            WeightInitGNNTemporal().init_model(model)
        self.assertCountEqual(initialized, [m.weight.data_ptr() for m in projections])
        for layer in projections:
            self.assertTrue(torch.all(layer.weight == 2.5))
            if layer.bias is not None:
                self.assertTrue(torch.all(layer.bias == 0))

    def test_all_spatial_operators_remain_trainable_after_initialization(self):
        graphs = [nasgnn.create_part_graph(np.ones((6, 27))) for _ in range(2)]
        for operator in ['gcn', 'gat', 'sage', 'gin']:
            for temporal in ['gru', 'lstm', 'mean_pool']:
                with self.subTest(operator=operator, temporal=temporal):
                    config = nasgnn.model_config(
                        f'[GNN1({operator}-8),Pool(mean),Temp({temporal}-8),Classif(2-8-0.5),Shared(0)]')
                    model = nasgnn.DynamicSpatioTemporalGNN(27, config)
                    WeightInitGNNTemporal('kaiming_normal').init_model(model)
                    loss = model([graphs], [graphs]).square().mean()
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


class SelectionTests(unittest.TestCase):
    def test_model_registries_and_default_configuration_use_canonical_names(self):
        self.assertEqual(set(MODELS), {'cnn', 'gnn', 'nasgnn', 'nasgnn_mean_pool',
                                      'minirocket', 'multirocket'})
        self.assertEqual(set(CLASSIFIER_MODULES), set(MODELS))
        self.assertTrue(all(public == internal for public, internal in SELECTED_MODELS.items()))
        config = load_config(Path(__file__).resolve().parents[1] / 'config.json')
        self.assertEqual(set(config['models']), set(SELECTED_MODELS))
        self.assertEqual(required_searches(config), {'nasgnn': 'gnn'})

    def test_standalone_neural_restores_validation_winner_without_refitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subjects, frames, raw, csv, features = fixture(root)
            events = []

            def epoch(model, loader, optimizer, criterion, is_training, return_predictions=False):
                ids = loader.dataset.df.SubjectID.tolist()
                events.append(('train' if is_training else 'test' if return_predictions else 'val', ids,
                               float(model.weight.item())))
                if is_training:
                    with torch.no_grad():
                        model.weight.add_(model.step)
                    return 0., metrics()
                score = .9 if model.step == 1 else .8
                if not return_predictions:
                    model.validation_calls += 1
                    score = score if model.validation_calls == 1 else 0.
                result = dict(metrics(), f1_score=score)
                return (0., result, np.array([.1, .9])) if return_predictions else (0., result)

            settings = dict(PART_KEYS=nasgnn.PART_KEYS, DEVICE='cpu', PATIENCE=1, EPOCHS=3,
                PRIMARY_METRIC='f1_score', ALL_METRICS=nasgnn.ALL_METRICS,
                DATA_CSV_PATH=csv, FEATURE_PICKLE_PATH=features, run_epoch=epoch,
                checkpoint_model_config=lambda params: {})
            grid = [dict(learning_rate=rate, batch_size=2, weight_decay=0., use_scaler=True)
                    for rate in [.001, .01]]
            for fold in [0, 1]:
                winner = training.train_neural_fold(settings, 'cnn', subjects, raw, fold, grid, 42,
                    lambda params: TinyModel(1 if params['learning_rate'] == .001 else 2),
                    TinyDataset, None, root)
                self.assertEqual(winner['fold_seed'], 42)
                self.assertEqual(winner['selection_epoch'], 1)
                self.assertEqual(float(winner['model_state']['weight'].item()), 1.)
                self.assertEqual(winner['stage'], 'training')
                self.assertNotIn('refit_epochs', winner)
                manifest = json.loads((root / f'fold_{fold + 1}/fold_manifest.json').read_text())
                self.assertEqual(manifest['fit_subjects'], frames['train'].SubjectID.tolist())
                self.assertEqual(manifest['classifier_fit'], 'train')
            self.assertEqual(len([event for event in events if event[0] == 'train']), 8)
            tests = [event for event in events if event[0] == 'test']
            self.assertEqual(len(tests), 2)
            self.assertTrue(all(event[2] == 1. for event in tests))
            self.assertTrue(all(ids == frames['train'].SubjectID.tolist()
                                for kind, ids, _ in events if kind == 'train'))

    def test_rocket_fits_train_only_and_keeps_selected_fitted_objects(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subjects, frames, raw, csv, features = fixture(root)
            pipelines = []
            FakeExtractor.fits = []

            def pipeline(params, seed):
                self.assertEqual(seed, 42)
                fitted = FakePipeline(params['C'])
                pipelines.append(fitted)
                return fitted

            def pad(sequences, length):
                tensor = np.zeros((len(sequences), sequences[0].shape[0], length))
                for index, sequence in enumerate(sequences):
                    size = min(length, sequence.shape[1])
                    tensor[index, :, :size] = sequence[:, :size]
                return tensor

            settings = dict(PART_KEYS=nasgnn.PART_KEYS, NUM_FEATURES=162, NUM_BASE_FEATURES=9,
                USE_TEMPORAL_SUMMARY_FEATURES=True, DEVICE='cpu', N_FOLDS=1,
                PRIMARY_METRIC='f1_score', ALL_METRICS=nasgnn.ALL_METRICS,
                DATA_CSV_PATH=csv, FEATURE_PICKLE_PATH=features, RESULTS_DIR=root / 'output',
                param_grid=dict(num_kernels=[84], C=[1, 10], penalty=['l2'], batch_size=[2]),
                pad_sequences=pad, extract_features_in_batches=lambda extractor, tensor, *_: extractor(tensor),
                calculate_metrics=lambda y, p: metrics(y, p))
            with patch.object(rocket_training, 'make_pipeline', side_effect=pipeline):
                output = rocket_training.run_rocket_experiment(settings, 'minirocket', FakeExtractor, 42)
            self.assertEqual(len(FakeExtractor.fits), 4)  # Two views per candidate, no winner refit.
            self.assertTrue(all(shape[0] == 4 and shape[2] == 12 for shape, _ in FakeExtractor.fits))
            self.assertTrue(all(abs(mean) < .2 for _, mean in FakeExtractor.fits))
            self.assertAlmostEqual(sum(mean for _, mean in FakeExtractor.fits), 0., places=6)
            self.assertEqual([p.fit_rows for p in pipelines], [[4], [4]])
            self.assertEqual([p.predictions for p in pipelines], [1, 2])  # Validation each; test winner only.
            result = json.loads((output / 'fold_1/results.json').read_text())
            self.assertEqual(result['best_params']['C'], 10)
            self.assertEqual(result['stage'], 'training')
            manifest = json.loads((output / 'fold_1/fold_manifest.json').read_text())
            self.assertEqual(manifest['fit_subjects'], frames['train'].SubjectID.tolist())
            saved = torch.load(output / 'fold_1' / result['checkpoint_file'], weights_only=False)
            self.assertIsNotNone(saved['scaler'])
            self.assertEqual(saved['max_len_a2c'], 12)

    def test_nas_cli_rejects_test_selection_and_non_f1_searches(self):
        parser = nasgnn.get_parser()
        defaults = parser.parse_args([])
        self.assertEqual((defaults.metric, defaults.architecture_metric, defaults.top_architectures,
                          defaults.selection_mode, defaults.seed), ('f1_score', 'f1_score', 1, 'validation', 42))
        for arguments in [['--selection_mode', 'test'], ['--metric', 'pr_auc'],
                          ['--architecture_metric', 'accuracy'], ['--top_architectures', '3']]:
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(arguments)

    def test_standalone_nas_uses_shared_trainer_and_evaluates_test_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subjects, frames, raw, csv, features = fixture(root)
            scaled_scaler, scaled = training.scale_features(raw, frames['train'], nasgnn.PART_KEYS)
            manifest = nasgnn.fold_manifest(frames, 1, csv, features)
            args = nasgnn.get_parser().parse_args(['--epochs', '1', '--patience', '1',
                '--batch_sizes', '2', '--learning_rates', '.001', '.01', '--weight_decays', '0'])
            selection = dict(fold=1, architecture_rank=1, metric='f1_score', best_val_metric=.9,
                net='[GNN1(sage-8),Pool(mean),Temp(mean_pool-0),Classif(1-8-0.5),Shared(0)]',
                replay_buffer=str(root / 'replay.csv'))
            events = []
            original = classifiers.run_epoch

            def epoch(model, loader, device, optimizer=None):
                events.append((optimizer is not None, loader.dataset.df.SubjectID.tolist()))
                return original(model, loader, device, optimizer)

            with patch.object(nasgnn, 'load_fold_data', return_value=(frames, scaled, scaled_scaler, manifest)), \
                 patch.object(nasgnn, 'validate_replay_source'), patch.object(nasgnn, 'DEVICE', 'cpu'), \
                 patch.object(classifiers, 'run_epoch', side_effect=epoch):
                result = nasgnn.evaluate_fold(args, [selection], root)
            self.assertEqual(result['selection_metric'], 'f1_score')
            self.assertEqual(result['selection_mode'], 'validation')
            self.assertEqual(result['test_evaluations'], 1)
            self.assertEqual(sum(ids == frames['test'].SubjectID.tolist() for _, ids in events), 1)
            self.assertTrue(all(ids == frames['train'].SubjectID.tolist() for train, ids in events if train))
            self.assertEqual(len(pd.read_csv(root / 'fold_1/test_candidates.csv')), 1)
            self.assertTrue(is_complete(root / 'fold_1', fold=1, model='nasgnn'))
            checkpoint = torch.load(root / 'fold_1/best_model.pt', weights_only=False)
            self.assertEqual(checkpoint['scaler']['fit_subjects'], frames['train'].SubjectID.tolist())
            self.assertEqual(checkpoint['seed'], 42)

    def test_nas_architecture_selection_uses_f1_and_rejects_old_searches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, _, csv, features = fixture(root)
            replay = root / 'replay.csv'
            pd.DataFrame(dict(net=['first', 'second'], train_flag=[True, True],
                              best_val_f1_score=[.6, .9], test_accuracy=[1., .1])).to_csv(replay)
            config = root / 'run_config.json'
            config.write_text(json.dumps(dict(metric='f1_score')))
            args = nasgnn.get_parser().parse_args(['--replay_buffers', f'1={replay}', '--folds', '1',
                '--allow_legacy_results', '--data_csv_path', str(csv), '--feature_pickle_path', str(features)])
            selected = nasgnn.select_architectures(args, {1: replay})
            self.assertEqual(len(selected[1]), 1)
            self.assertEqual(selected[1][0]['net'], 'second')
            config.write_text(json.dumps(dict(metric='accuracy')))
            with self.assertRaisesRegex(ValueError, 'validation-F1 search'):
                nasgnn.select_architectures(args, {1: replay})

    def test_nas_main_runs_on_real_fold_files_with_optional_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, frames, _, csv, features = fixture(root)
            architecture = '[GNN1(sage-8),Pool(mean),Temp(mean_pool-0),Classif(1-8-0.5),Shared(0)]'
            replay = root / 'replay.csv'
            pd.DataFrame(dict(net=[architecture], train_flag=[True], best_val_f1_score=[.9])).to_csv(replay)
            (root / 'run_config.json').write_text(json.dumps(dict(metric='f1_score')))
            nasgnn.write_json(root / 'fold_manifest.json', nasgnn.fold_manifest(frames, 1, csv, features))
            for no_weights in [False, True]:
                with self.subTest(no_weights=no_weights):
                    output = root / ('metrics_only' if no_weights else 'with_weights')
                    arguments = ['--replay_buffers', f'1={replay}', '--folds', '1',
                        '--data_csv_path', str(csv), '--feature_pickle_path', str(features),
                        '--output_dir', str(output), '--epochs', '1', '--patience', '1',
                        '--batch_sizes', '2', '--learning_rates', '.001', '--weight_decays', '0']
                    if no_weights:
                        arguments.append('--no_save_weights')
                    with patch.object(nasgnn, 'DEVICE', 'cpu'):
                        nasgnn.main(arguments)
                    self.assertTrue(is_complete(output / 'fold_1', fold=1, model='nasgnn'))
                    self.assertEqual((output / 'fold_1/best_model.pt').exists(), not no_weights)
                    result = json.loads((output / 'fold_1/results.json').read_text())
                    self.assertEqual(result['seed'], 42)
                    self.assertEqual(result['architecture'], architecture)
                    self.assertTrue((output / 'summary.csv').exists())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
