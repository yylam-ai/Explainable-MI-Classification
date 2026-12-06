"""Fold-specific NAS-GNN model definitions and standalone evaluation.

Select one architecture per fold by search validation F1, train on training
subjects only, select the final checkpoint by validation F1, and evaluate the
fixed winner on test subjects once.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, GINConv,
    global_mean_pool, global_max_pool, global_add_pool,
)
from torch.nn.utils.rnn import pack_sequence

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score, confusion_matrix, average_precision_score
from sklearn.preprocessing import StandardScaler
import argparse
import copy
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# --- Configuration ---
DATA_CSV_PATH = "DataSplits/gnn_temporal_data_part_features/synchronized_temporal_gnn_data_5fold.csv"
FEATURE_PICKLE_PATH = "DataSplits/gnn_temporal_data_part_features/temporal_geometric_part_features.pkl"
SEARCH_DIR = "runs_gnn_temporal"
RESULTS_DIR = "output_time_series/nasgnn"
FOLDS = [1, 2, 3, 4, 5]
TOP_ARCHITECTURES = 1
PATIENCE = 20
PRIMARY_METRIC = 'f1_score'
SELECTION_MODE = 'validation'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

PART_KEYS = [
    'left_part_2', 'left_part_3', 'left_part_4',
    'right_part_2', 'right_part_3', 'right_part_4',
]
FEATURE_MODE = 'all'
FEATURE_INDICES = slice(0, 9)
USE_TEMPORAL_SUMMARY_FEATURES = True
NUM_NODE_FEATURES = 27
ALL_METRICS = [
    'auc', 'pr_auc', 'accuracy', 'sensitivity',
    'f1_score', 'precision', 'specificity', 'f2_score',
]
param_grid = {
    'learning_rate': [1e-3, 5e-3],
    'batch_size': [16, 32, 64],
    'weight_decay': [1e-5, 1e-4],
    'use_sampler': [False],
    'use_scaler': [True],
    'epochs': [100],
}


# --- Metrics and Training ---

def calculate_metrics(y_true, y_prob, threshold=0.5):
    y_true, y_prob = y_true.numpy(), y_prob.numpy()
    try: auc = roc_auc_score(y_true, y_prob)
    except ValueError: auc = 0.5
    try: pr_auc = average_precision_score(y_true, y_prob)
    except ValueError: pr_auc = np.sum(y_true) / len(y_true) if len(y_true) > 0 else 0
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1_score_val = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    beta = 2
    f2_score = (1 + beta**2) * (precision * sensitivity) / ((beta**2 * precision) + sensitivity) if ((beta**2 * precision) + sensitivity) > 0 else 0.0
    return {"auc": auc, "pr_auc": pr_auc, "accuracy": accuracy, "sensitivity": sensitivity, "specificity": specificity, "precision": precision, "f1_score": f1_score_val, "f2_score": f2_score, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


# --- Dataset ---
def create_part_graph(node_features_array):
    x = torch.tensor(node_features_array, dtype=torch.float)
    source_nodes = [0, 1, 1, 2, 3, 4, 4, 5, 2, 3, 5, 0]
    target_nodes = [1, 0, 2, 1, 4, 3, 5, 4, 3, 2, 0, 5]
    edge_sources = source_nodes + target_nodes
    edge_targets = target_nodes + source_nodes
    edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
    return Data(x=x, edge_index=edge_index)

class EchoCycleDataset(Dataset):
    def __init__(self, df, feature_data):
        self.df = df
        self.feature_data = feature_data
    def __len__(self): return len(self.df)
    def _get_cycle_graphs(self, subject_id, view_type):
        graphs = []
        try:
            subject_data = self.feature_data[view_type][subject_id]
            num_frames = subject_data[PART_KEYS[0]].shape[0]
            if num_frames == 0: return []

            summary_stats = {}
            if USE_TEMPORAL_SUMMARY_FEATURES:
                for key in PART_KEYS:
                    time_series_data = subject_data[key][:, FEATURE_INDICES]
                    mean_features = np.mean(time_series_data, axis=0)
                    std_features = np.std(time_series_data, axis=0)
                    summary_stats[key] = np.concatenate((mean_features, std_features))

            for frame_idx in range(num_frames):
                node_features_list = []
                for key in PART_KEYS:
                    instantaneous_features = subject_data[key][frame_idx, FEATURE_INDICES]

                    if USE_TEMPORAL_SUMMARY_FEATURES:
                        temporal_summary_vec = summary_stats[key]
                        combined_features = np.concatenate((instantaneous_features, temporal_summary_vec))
                        node_features_list.append(combined_features)
                    else:
                        node_features_list.append(instantaneous_features)
                node_features_array = np.array(node_features_list)
                graphs.append(create_part_graph(node_features_array))
        except KeyError as e: raise e
        return graphs
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        subject_id, label = row['SubjectID'], torch.tensor(row['MI_Label'], dtype=torch.float)
        a2c_graphs = self._get_cycle_graphs(subject_id, 'A2C')
        a4c_graphs = self._get_cycle_graphs(subject_id, 'A4C')
        return a2c_graphs, a4c_graphs, label


# --- Dynamic Model ---
def parse_model_state_string(state_string):
    """Parses the model architecture string into a configuration dictionary."""
    config = {}
    parts = state_string.strip('[]').split(',')
    for part in parts:
        match = re.match(r"(\w+)\((.+)\)", part)
        if not match: raise ValueError(f"Invalid part format: {part}")
        key, value_str = match.groups()
        values = value_str.split('-')
        if key == 'GNN1':
            config['gnn1_type'] = values[0]
            config['gnn1_dim'] = int(values[1])
        elif key == 'GNN2':
            config['gnn2_type'] = values[0]
            config['gnn2_dim'] = int(values[1])
        elif key == 'Pool':
            config['pool_type'] = values[0]
        elif key == 'Temp':
            config['temporal_type'] = values[0]
            if len(values) > 1: config['rnn_dim'] = int(values[1])
        elif key == 'Classif':
            config['fc_layers'] = int(values[0])
            config['fc_dim'] = int(values[1])
            config['dropout'] = float(values[2])
        elif key == 'Shared':
            config['shared_encoder'] = bool(int(values[0]))
    return config

def _create_gnn_layer(layer_type, in_dim, out_dim):
    if layer_type == 'gcn': return GCNConv(in_dim, out_dim)
    elif layer_type == 'gat': return GATConv(in_dim, out_dim, heads=4, concat=True)
    elif layer_type == 'sage': return SAGEConv(in_dim, out_dim)
    elif layer_type == 'gin':
        mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        return GINConv(mlp)
    else: raise ValueError(f"Unknown GNN layer type: {layer_type}")

def _get_pooling_fn(pool_type):
    if pool_type == 'mean': return global_mean_pool
    elif pool_type == 'max': return global_max_pool
    elif pool_type == 'add': return global_add_pool
    else: raise ValueError(f"Unknown pooling type: {pool_type}")

class GraphEncoder(nn.Module):
    def __init__(self, in_dim, config):
        super().__init__()
        # --- GNN Layer 1 (always present) ---
        self.gnn1_type = config['gnn1_type']
        gnn1_in_dim = in_dim
        gnn1_out_dim = config['gnn1_dim']
        self.conv1 = _create_gnn_layer(self.gnn1_type, gnn1_in_dim, gnn1_out_dim)

        # The input dimension for the next layer depends on the output of the first
        gnn2_in_dim = gnn1_out_dim * 4 if self.gnn1_type == 'gat' else gnn1_out_dim

        # --- GNN Layer 2 (optional) ---
        self.conv2 = None
        self.gnn2_type = None
        # Check if GNN2 is defined in the configuration
        if config.get('gnn2_type') not in (None, 'none'):
            self.gnn2_type = config['gnn2_type']
            gnn2_out_dim = config['gnn2_dim']
            self.conv2 = _create_gnn_layer(self.gnn2_type, gnn2_in_dim, gnn2_out_dim)
            # If GNN2 exists, the final output dimension is determined by it
            self.output_dim = gnn2_out_dim * 4 if self.gnn2_type == 'gat' else gnn2_out_dim
        else:
            # If GNN2 does not exist, the final output dimension is from GNN1
            self.output_dim = gnn2_in_dim

        # --- Pooling Layer ---
        self.pooling_fn = _get_pooling_fn(config['pool_type'])

    def forward(self, x, edge_index, batch):
        # Apply first GNN layer
        x = F.relu(self.conv1(x, edge_index))

        # Apply second GNN layer if it exists
        if self.conv2 is not None:
            x = self.conv2(x, edge_index)

        # Apply global pooling
        return self.pooling_fn(x, batch)

class DynamicSpatioTemporalGNN(nn.Module):
    def __init__(self, in_dim, config):
        super().__init__()
        self.config = config
        self.shared_encoder = config['shared_encoder']
        self.temporal_type = config['temporal_type']
        if self.shared_encoder:
            self.graph_encoder = GraphEncoder(in_dim, config)
            encoder_out_dim = self.graph_encoder.output_dim
        else:
            self.graph_encoder_a2c = GraphEncoder(in_dim, config)
            self.graph_encoder_a4c = GraphEncoder(in_dim, config)
            encoder_out_dim = self.graph_encoder_a2c.output_dim
        if self.temporal_type == 'gru':
            self.rnn_a2c = nn.GRU(encoder_out_dim, config['rnn_dim'], batch_first=True)
            self.rnn_a4c = nn.GRU(encoder_out_dim, config['rnn_dim'], batch_first=True)
            temporal_out_dim = config['rnn_dim']
        elif self.temporal_type == 'lstm':
            self.rnn_a2c = nn.LSTM(encoder_out_dim, config['rnn_dim'], batch_first=True)
            self.rnn_a4c = nn.LSTM(encoder_out_dim, config['rnn_dim'], batch_first=True)
            temporal_out_dim = config['rnn_dim']
        else: temporal_out_dim = encoder_out_dim
        classifier_input_dim = temporal_out_dim * 2
        layers = []
        fc_in_dim = classifier_input_dim
        for i in range(config['fc_layers']):
            fc_out_dim = config['fc_dim'] if i < config['fc_layers'] - 1 else 1
            layers.append(nn.Linear(fc_in_dim, fc_out_dim))
            if i < config['fc_layers'] - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(config['dropout']))
            fc_in_dim = fc_out_dim
        if config['fc_layers'] == 1: self.classifier = nn.Linear(classifier_input_dim, 1)
        else: self.classifier = nn.Sequential(*layers)
    def forward(self, a2c_cycles, a4c_cycles):
        if self.shared_encoder:
            a2c_embed = self._process_cycle(a2c_cycles, self.graph_encoder, getattr(self, 'rnn_a2c', None))
            a4c_embed = self._process_cycle(a4c_cycles, self.graph_encoder, getattr(self, 'rnn_a4c', None))
        else:
            a2c_embed = self._process_cycle(a2c_cycles, self.graph_encoder_a2c, getattr(self, 'rnn_a2c', None))
            a4c_embed = self._process_cycle(a4c_cycles, self.graph_encoder_a4c, getattr(self, 'rnn_a4c', None))
        fused_embedding = torch.cat([a2c_embed, a4c_embed], dim=1)
        return self.classifier(fused_embedding)
    def _process_cycle(self, cycles, graph_encoder, rnn):
        device = next(self.parameters()).device
        non_empty_cycles = [cycle for cycle in cycles if cycle]
        if self.temporal_type in ['gru', 'lstm']: output_dim = rnn.hidden_size
        else: output_dim = graph_encoder.output_dim
        if not non_empty_cycles: return torch.zeros(len(cycles), output_dim, device=device)
        lengths = [len(cycle) for cycle in non_empty_cycles]
        all_frames = [frame for cycle in non_empty_cycles for frame in cycle]
        batched_frames = Batch.from_data_list(all_frames).to(device)
        frame_embeddings = graph_encoder(batched_frames.x, batched_frames.edge_index, batched_frames.batch)
        sequences = torch.split(frame_embeddings, lengths)
        if self.temporal_type in ['gru', 'lstm']:
            packed_sequences = pack_sequence(sequences, enforce_sorted=False)
            _, hidden = rnn(packed_sequences)
            if isinstance(hidden, tuple): hidden = hidden[0]
            cycle_embeddings = hidden[-1]
        else:
            mean_embeddings = [torch.mean(seq, dim=0) for seq in sequences]
            cycle_embeddings = torch.stack(mean_embeddings)
        final_embeddings = torch.zeros(len(cycles), output_dim, device=device)
        non_empty_indices = [i for i, cycle in enumerate(cycles) if cycle]
        final_embeddings[non_empty_indices] = cycle_embeddings
        return final_embeddings


# --- Fold Splits and Search Results ---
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

def select_top_architectures(replay, metric="f1_score", top_k=1):
    if top_k < 1:
        raise ValueError('top_k must be positive.')
    column = f"best_val_{metric}"
    required = {"net", "train_flag", column}
    if not required.issubset(replay.columns):
        raise ValueError(f"Replay buffer is missing {sorted(required - set(replay.columns))}")
    scores = pd.to_numeric(replay[column], errors="coerce")
    successful = replay["train_flag"].astype(str).str.lower().isin(["true", "1", "1.0"])
    candidates = replay.loc[successful & np.isfinite(scores) & replay["net"].notna()].copy()
    candidates[column] = scores.loc[candidates.index]
    candidates = candidates.sort_values(column, ascending=False, kind="stable").drop_duplicates("net")
    if candidates.empty:
        raise ValueError("No successfully trained architectures with finite validation scores.")
    return [
        dict(architecture_rank=rank, net=str(row['net']), metric=metric,
             best_val_metric=float(row[column]))
        for rank, (_, row) in enumerate(candidates.head(top_k).iterrows(), start=1)
    ]


def select_best_architecture(replay, metric="f1_score"):
    best = select_top_architectures(replay, metric, top_k=1)[0]
    return {key: value for key, value in best.items() if key != 'architecture_rank'}


def find_replay(fold_dir, final_only=True):
    fold_dir = Path(fold_dir)
    labels = ["final"] if final_only else ["final", "latest"]
    for label in labels:
        for suffix in (".csv.gz", ".csv"):
            path = fold_dir / f"replay_buffer_gnn_temporal_{label}{suffix}"
            if path.is_file():
                return path
    raise FileNotFoundError(f"No {'final ' if final_only else ''}replay buffer in {fold_dir}.")


def resolve_search_replay(search_dir, fold, run_datetime=None, final_only=True):
    """Resolve a fold-first root, fold directory, or explicitly selected run.

    At a root/fold directory, choose the latest timestamp with a usable replay
    file. Verification-only or interrupted runs without a checkpoint are skipped.
    """
    root = Path(search_dir)
    manifest = root / 'fold_manifest.json'
    if manifest.is_file():
        if json.loads(manifest.read_text()).get('fold') != fold:
            raise ValueError(f'{root} does not contain fold {fold}.')
        if run_datetime is not None and root.name != run_datetime:
            raise ValueError('--search_datetime/--resume_datetime differs from the selected run directory.')
        return find_replay(root, final_only=final_only)
    parent = root if root.name == f'fold_{fold}' else root / f'fold_{fold}'
    # Read the previous timestamp/fold layout too, for explicit external paths.
    if (parent / 'fold_manifest.json').is_file():
        return resolve_search_replay(parent, fold, run_datetime, final_only)
    if run_datetime is not None:
        candidate = parent / run_datetime
        if not (candidate / 'fold_manifest.json').is_file():
            raise FileNotFoundError(f'No recorded fold {fold} search at {candidate}.')
        return resolve_search_replay(candidate, fold, final_only=final_only)
    if parent.is_dir():
        candidates = sorted(
            (path for path in parent.iterdir() if path.is_dir()
             and re.fullmatch(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:_\d+)?', path.name)),
            reverse=True,
        )
        for candidate in candidates:
            if not (candidate / 'fold_manifest.json').is_file():
                continue
            try:
                return resolve_search_replay(candidate, fold, final_only=final_only)
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f'No usable {"completed " if final_only else ""}search for fold {fold} in {root}.')


# --- Fold Data Loading ---

def collate_temporal_graphs(batch):
    a2c_cycles, a4c_cycles, labels = zip(*batch)
    return list(a2c_cycles), list(a4c_cycles), torch.stack(labels)


def load_fold_data(args, fold):
    full_df = pd.read_csv(args.data_csv_path)
    frames = split_fold_frames(full_df, fold)
    with open(args.feature_pickle_path, 'rb') as stream:
        raw_feature_data = pickle.load(stream)
    training_features = [
        raw_feature_data[view][subject][part]
        for subject in frames['train']['SubjectID']
        for view in ['A2C', 'A4C'] if subject in raw_feature_data[view]
        for part in PART_KEYS
    ]
    if not training_features:
        raise ValueError(f'No training features found for fold {fold}.')
    scaler = StandardScaler().fit(np.vstack(training_features))
    scaled_feature_data = copy.deepcopy(raw_feature_data)
    for view in ['A2C', 'A4C']:
        for subject in scaled_feature_data[view]:
            for part in PART_KEYS:
                values = raw_feature_data[view][subject][part]
                if len(values):
                    scaled_feature_data[view][subject][part] = scaler.transform(values)
    manifest = fold_manifest(frames, fold, args.data_csv_path, args.feature_pickle_path)
    return frames, scaled_feature_data, scaler, manifest


# --- Evaluation and Main Execution ---
def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--search_dir', help='Search root, fold directory, or one run; selects latest completed search per fold.')
    source.add_argument('--replay_buffers', nargs='+', metavar='FOLD=PATH',
                        help='Explicit per-fold files, including old runs with a known split.')
    parser.add_argument('--search_datetime', help='Select a specific datetime under each fold instead of the latest completed run.')
    parser.add_argument('--folds', '--fold', nargs='+', type=int, choices=range(1, 6), default=FOLDS)
    parser.add_argument('--architecture_metric', choices=['f1_score'], default=PRIMARY_METRIC,
                        help='Select the architecture by search validation F1.')
    parser.add_argument('--top_architectures', type=int, choices=[1], default=TOP_ARCHITECTURES,
                        help='Retain exactly one validation-F1 architecture per fold.')
    parser.add_argument('--metric', choices=['f1_score'], default=PRIMARY_METRIC,
                        help='Select the final checkpoint by validation F1.')
    parser.add_argument('--selection_mode', choices=['validation'], default=SELECTION_MODE,
                        help='Evaluate the validation winner on test subjects once.')
    parser.add_argument('--learning_rates', nargs='+', type=float, default=param_grid['learning_rate'])
    parser.add_argument('--batch_sizes', nargs='+', type=int, default=param_grid['batch_size'])
    parser.add_argument('--weight_decays', nargs='+', type=float, default=param_grid['weight_decay'])
    parser.add_argument('--epochs', type=int, default=param_grid['epochs'][0])
    parser.add_argument('--patience', type=int, default=PATIENCE)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_csv_path', default=str(DATA_CSV_PATH))
    parser.add_argument('--feature_pickle_path', default=str(FEATURE_PICKLE_PATH))
    parser.add_argument('--output_dir', help='Defaults to output_time_series/nasgnn/<UTC timestamp>.')
    parser.add_argument('--no_save_weights', action='store_true', help='Save metrics/predictions without weights.')
    parser.add_argument('--select_only', action='store_true', help='Verify splits and export architecture choices without training.')
    parser.add_argument('--allow_legacy_results', action='store_true',
                        help='Accept explicitly mapped old CSVs without fold manifests; verify their original folds first.')
    return parser


def resolve_sources(args):
    if args.search_dir:
        return {fold: resolve_search_replay(args.search_dir, fold, args.search_datetime) for fold in args.folds}
    mapping = {}
    for item in args.replay_buffers:
        try:
            fold_string, path = item.split('=', 1)
            fold = int(fold_string)
        except ValueError as error:
            raise ValueError('--replay_buffers requires FOLD=PATH entries.') from error
        if fold not in range(1, 6) or fold in mapping or not Path(path).is_file():
            raise ValueError(f'Invalid, duplicate, or missing replay file: {item}')
        mapping[fold] = Path(path)
    missing = set(args.folds) - set(mapping)
    if missing:
        raise ValueError(f'Missing explicit replay files for folds {sorted(missing)}; set --folds accordingly.')
    return {fold: mapping[fold] for fold in args.folds}


def select_architectures(args, sources):
    # Preflight every requested fold before starting any expensive training.
    full_df = pd.read_csv(args.data_csv_path)
    selections = {}
    for fold, path in sources.items():
        frames = split_fold_frames(full_df, fold)
        manifest = fold_manifest(frames, fold, args.data_csv_path, args.feature_pickle_path)
        validate_replay_source(path, manifest, args.allow_legacy_results and bool(args.replay_buffers))
        replay = pd.read_csv(path, index_col=0)
        metric = args.architecture_metric
        config_path = path.parent / 'run_config.json'
        if config_path.is_file() and json.loads(config_path.read_text()).get('metric') != 'f1_score':
            raise ValueError(f'NAS-GNN requires a validation-F1 search: {path}')
        if metric != 'f1_score' or args.top_architectures != 1:
            raise ValueError('Select exactly one architecture by validation F1.')
        selections[fold] = [
            dict(fold=fold, replay_buffer=str(path.resolve()), **architecture)
            for architecture in select_top_architectures(replay, metric, args.top_architectures)
        ]
    return selections


def model_config(net):
    config = parse_model_state_string(net)
    # NAS omits GNN2(...) entirely for single-layer encoders.
    config.setdefault('gnn2_type', 'none')
    config.setdefault('gnn2_dim', 0)
    return config


def evaluate_fold(args, selections, output):
    """Use the same train-only, validation-F1 trainer as the root launchers."""
    from classifiers import train_neural
    from progress import complete

    if (args.metric != 'f1_score' or args.selection_mode != 'validation'
            or len(selections) != 1 or selections[0]['metric'] != 'f1_score'):
        raise ValueError('NAS-GNN requires one validation-F1 architecture and validation-only checkpoint selection.')
    selection = selections[0]
    fold = selection['fold']
    frames, feature_data, scaler, manifest = load_fold_data(args, fold)
    validate_replay_source(selection['replay_buffer'], manifest,
                           args.allow_legacy_results and bool(args.replay_buffers))
    fold_output = output / f'fold_{fold}'
    fold_output.mkdir(parents=True, exist_ok=True)
    write_json(fold_output / 'selected_architecture.json', selection)
    pd.DataFrame(selections).to_csv(fold_output / 'selected_architectures.csv', index=False)
    config = dict(seed=args.seed, device=str(DEVICE), workers=args.workers,
        classifier=dict(procedure='validation_only', seed=args.seed, epochs=args.epochs,
            patience=args.patience, metric='f1_score', max_grid_candidates=None,
            grid_overrides={'nasgnn': dict(learning_rate=args.learning_rates,
                batch_size=args.batch_sizes, weight_decay=args.weight_decays)}))
    scaler_state = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
        var=scaler.var_.tolist(), n_features_in=int(scaler.n_features_in_),
        fit_subjects=frames['train'].SubjectID.tolist(), fit='training_subjects_only')
    train_neural('nasgnn', frames, feature_data, scaler_state, manifest,
                 config, fold_output, torch.device(DEVICE), selection['net'])
    result = dict(selection, **json.loads((fold_output / 'results.json').read_text()))
    result.update(validation_metric='f1_score', validation_rank=1, test_evaluations=1)
    write_json(fold_output / 'results.json', result)
    records = pd.DataFrame([dict(result, selected=True)])
    records.to_csv(fold_output / 'test_candidates.csv', index=False)
    records.to_csv(fold_output / 'architecture_results.csv', index=False)
    marker = json.loads((fold_output / 'completion.json').read_text())
    files = [*marker['artifacts'], 'selected_architecture.json', 'selected_architectures.csv',
             'test_candidates.csv', 'architecture_results.csv']
    if args.no_save_weights:
        (fold_output / 'best_model.pt').unlink()
        files.remove('best_model.pt')
    complete(fold_output, dict(fold=fold, model='nasgnn', test_evaluations=1,
                              weights_saved=not args.no_save_weights), files)
    return result


def save_summary(results, output):
    frame = pd.DataFrame(results)
    frame.to_csv(output / 'fold_metrics.csv', index=False)
    columns = [f'test_{metric}' for metric in ALL_METRICS]
    summary = frame[columns].agg(['mean', 'std'])
    summary.to_csv(output / 'summary.csv')
    with (output / 'nasgnn.txt').open('w') as stream:
        stream.write('One architecture per fold selected by search validation F1.\n')
        stream.write('Train-only fitting; checkpoint selected by validation F1; test evaluated once.\n')
        stream.write('Classification threshold: probability > 0.5.\n')
        for result in results:
            stream.write(f"\n---------- FOLD {result['fold']} ----------\n")
            stream.write(f"NAS architecture rank {result['architecture_rank']}: {result['net']}\n")
            stream.write(f"NAS validation {result['metric']}: {result['best_val_metric']:.6f}\n")
            stream.write(f"Retraining validation {result['validation_metric']}: {result['val_score']:.6f}\n")
            stream.write(f"Best training parameters: {result['best_params']}\n")
            stream.write(f"Selection: {result['selection_metric']}; validation rank {result['validation_rank']}\n")
            stream.write(f"Confusion matrix: [[{int(result['test_tn'])} {int(result['test_fp'])}] "
                         f"[{int(result['test_fn'])} {int(result['test_tp'])}]]\n")
            for metric in ALL_METRICS:
                stream.write(f"{metric}: {result[f'test_{metric}']:.6f}\n")
        stream.write('\nMean and sample standard deviation over evaluated folds:\n')
        stream.write(summary.to_string() + '\n')
    print(summary.to_string())


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    if args.search_dir is None and args.replay_buffers is None:
        args.search_dir = SEARCH_DIR
    if (min(args.top_architectures, args.epochs, args.patience, *args.batch_sizes) < 1 or args.workers < 0
            or any(rate <= 0 for rate in args.learning_rates) or any(value < 0 for value in args.weight_decays)):
        parser.error('Architecture count, epochs, patience, batches, and learning rates must be positive; workers and weight decay nonnegative.')
    if len(set(args.folds)) != len(args.folds):
        parser.error('Specify each fold once.')
    if args.search_datetime and not args.search_dir:
        parser.error('--search_datetime requires --search_dir.')
    if FEATURE_MODE != 'all' or not USE_TEMPORAL_SUMMARY_FEATURES:
        parser.error('This NAS pipeline matches nasgnn.py with FEATURE_MODE=all and temporal summaries enabled.')
    print(f'Using device: {DEVICE}')
    print(f'Validation metric: {args.metric}; final selection: {args.selection_mode}')
    sources = resolve_sources(args)
    selections = select_architectures(args, sources)
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S_%f')
    output = Path(args.output_dir) if args.output_dir else Path(RESULTS_DIR) / stamp
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'evaluation_config.json', vars(args))
    shortlisted = [item for fold_selections in selections.values() for item in fold_selections]
    pd.DataFrame(shortlisted).to_csv(output / 'selected_architectures.csv', index=False)
    for selection in shortlisted:
        print(f"Fold {selection['fold']}, NAS rank {selection['architecture_rank']}: {selection['net']} "
              f"(validation {selection['metric']}={selection['best_val_metric']:.6f})")
    if args.select_only:
        print(f'Verified architecture selections: {output}')
        return
    results = []
    for selection in selections.values():
        results.append(evaluate_fold(args, selection, output))
        # Persist completed folds even if a later fold is interrupted.
        save_summary(results, output)
    print(f'\nEvaluation results: {output}')


if __name__ == '__main__':
    main()
