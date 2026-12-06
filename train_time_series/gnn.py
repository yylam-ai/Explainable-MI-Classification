if __package__:
    from .training import EarlyStopping, run_cli, run_neural_experiment
else:
    from training import EarlyStopping, run_cli, run_neural_experiment

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from torch.nn.utils.rnn import pack_sequence
from torch.utils.data import WeightedRandomSampler

import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
import pprint
import os
import copy

# --- Configuration ---
DATA_CSV_PATH = "DataSplits/gnn_temporal_data_part_features/synchronized_temporal_gnn_data_5fold.csv"
FEATURE_PICKLE_PATH = "DataSplits/gnn_temporal_data_part_features/temporal_geometric_part_features.pkl"

N_FOLDS = 5
PATIENCE = 20

PART_KEYS = [
    'left_part_2', 'left_part_3', 'left_part_4',
    'right_part_2', 'right_part_3', 'right_part_4'
]
NUM_NODES = len(PART_KEYS)

USE_TEMPORAL_SUMMARY_FEATURES = True
NUM_BASE_NODE_FEATURES = 9
NUM_NODE_FEATURES = NUM_BASE_NODE_FEATURES * 3 if USE_TEMPORAL_SUMMARY_FEATURES else NUM_BASE_NODE_FEATURES
print(f"Using temporal summary features: {USE_TEMPORAL_SUMMARY_FEATURES}")
print(f"Number of node features: {NUM_NODE_FEATURES}")


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# --- Hyperparameter Grid ---
param_grid = {
    'learning_rate': [1e-3],
    'batch_size': [32],
    'graph_out_dim': [64],
    'rnn_hidden_dim': [32],
    'dropout_rate': [0.5, 0.7],
    'weight_decay': [1e-5, 1e-4],
    'shared_gnn_encoder': [False],
    'use_sampler': [False],
    'use_scaler': [True],
    'use_rnn': [True],
    'epochs': [100]
}

RESULTS_DIR = "output_time_series_clean"
FORMATTED_RESULTS_FILE_PATH = os.path.join(RESULTS_DIR, "gnn3.txt")

PRIMARY_METRIC = 'f1_score'
ALL_METRICS = ['auc', 'pr_auc', 'accuracy', 'sensitivity', 'f1_score', 'precision', 'specificity', 'f2_score']


def save_formatted_results(results_df, filepath):
    print(f"Saving formatted results to: {filepath}")
    with open(filepath, 'w') as f:
        if results_df.empty:
            f.write("No results to display.")
            return
            
        for fold_num in sorted(results_df['fold'].unique()):
            f.write(f"\n\n{'----------'}FOLD {fold_num - 1}{'-------------'}\n\n")
            
            # Get all results for this fold
            fold_results = results_df[results_df['fold'] == fold_num]
            
            # Sort by validation F1-score to find the best
            best_model_in_fold = fold_results.sort_values(
                by=['val_score'], ascending=[False], kind='stable'
            ).iloc[0]
            
            row = best_model_in_fold
            f.write(f"\n--- Best Model for Fold (selected by validation F1; Test Accuracy: {row['test_accuracy']:.4f}, Test F1: {row['test_f1_score']:.4f}) ---\n")
            tn, fp, fn, tp = row['test_tn'], row['test_fp'], row['test_fn'], row['test_tp']
            f.write(f"Confusion Matrix :[[{int(tn)} {int(fp)}]\n [{int(fn)} {int(tp)}]]\n\n")
            f.write(f"Optimized on Validation Set for: {PRIMARY_METRIC.upper()} (Val Score: {row['val_score']:.4f})\n")
            f.write(f"Sensitivity:{row['test_sensitivity'] * 100:.4f}\n")
            f.write(f"Specificity:{row['test_specificity'] * 100:.4f}\n")
            f.write(f"Precision:{row['test_precision'] * 100:.4f}\n")
            f.write(f"F1-Score:{row['test_f1_score'] * 100:.4f}\n")
            f.write(f"F2-Score:{row['test_f2_score'] * 100:.4f}\n")
            f.write(f"Accuracy:{row['test_accuracy'] * 100:.4f}\n")
            f.write(f"AUC:{row['test_auc']:.4f}\n")
            f.write(f"PR-AUC:{row['test_pr_auc']:.4f}\n")
            f.write(f"Best parameters:{row['best_params']}\n\n")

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

def run_epoch(model, loader, optimizer, criterion, is_training, return_predictions=False):
    model.train() if is_training else model.eval()
    total_loss, all_preds, all_labels = 0, [], []
    with torch.set_grad_enabled(is_training):
        for a2c_cycles, a4c_cycles, labels in loader:
            labels_dev = labels.to(DEVICE).unsqueeze(1)
            all_labels.append(labels)
            if is_training: optimizer.zero_grad()
            out = model(a2c_cycles, a4c_cycles)
            loss = criterion(out, labels_dev)
            if is_training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            all_preds.append(torch.sigmoid(out).detach().cpu())
    avg_loss = total_loss / len(loader)
    all_labels = torch.cat(all_labels)
    all_preds = torch.cat(all_preds).squeeze()
    metrics = calculate_metrics(all_labels, all_preds)
    if return_predictions:
        return avg_loss, metrics, all_preds.numpy()
    return avg_loss, metrics

# --- Dataset ---
def create_part_graph(node_features_array):
    x = torch.tensor(node_features_array, dtype=torch.float)
    # source_nodes = [0, 1, 1, 2, 3, 4, 4, 5] + [0, 1, 2, 3, 4, 5]
    # target_nodes = [1, 0, 2, 1, 4, 3, 5, 4] + [5, 4, 3, 2, 1, 0]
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
                    time_series_data = subject_data[key]
                    mean_features = np.mean(time_series_data, axis=0)
                    std_features = np.std(time_series_data, axis=0)
                    summary_stats[key] = np.concatenate((mean_features, std_features))

            for frame_idx in range(num_frames):
                node_features_list = []
                for key in PART_KEYS:
                    instantaneous_features = subject_data[key][frame_idx]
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

# --- Model Classes (Unchanged) ---
class GraphEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return global_mean_pool(x, batch)

class SpatioTemporalGNN(nn.Module):
    def __init__(self, graph_in_dim, graph_hidden_dim, graph_out_dim, rnn_hidden_dim, num_rnn_layers, dropout_rate, shared_gnn_encoder=False, use_rnn=True):
        super().__init__()
        self.shared_gnn_encoder = shared_gnn_encoder
        self.use_rnn = use_rnn
        self.graph_out_dim = graph_out_dim

        if self.shared_gnn_encoder:
            self.graph_encoder = GraphEncoder(in_channels=graph_in_dim, hidden_channels=graph_hidden_dim, out_channels=graph_out_dim)
        else:
            self.graph_encoder_a2c = GraphEncoder(in_channels=graph_in_dim, hidden_channels=graph_hidden_dim, out_channels=graph_out_dim)
            self.graph_encoder_a4c = GraphEncoder(in_channels=graph_in_dim, hidden_channels=graph_hidden_dim, out_channels=graph_out_dim)

        if self.use_rnn:
            self.rnn_a2c = nn.GRU(input_size=graph_out_dim, hidden_size=rnn_hidden_dim, num_layers=num_rnn_layers, batch_first=True)
            self.rnn_a4c = nn.GRU(input_size=graph_out_dim, hidden_size=rnn_hidden_dim, num_layers=num_rnn_layers, batch_first=True)
            classifier_input_dim = rnn_hidden_dim * 2
        else:
            classifier_input_dim = graph_out_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, graph_out_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(graph_out_dim // 2, 1)
        )

    def forward(self, a2c_cycles, a4c_cycles):
        if self.shared_gnn_encoder:
            a2c_embeddings = self._process_cycle(a2c_cycles, self.graph_encoder, getattr(self, 'rnn_a2c', None))
            a4c_embeddings = self._process_cycle(a4c_cycles, self.graph_encoder, getattr(self, 'rnn_a4c', None))
        else:
            a2c_embeddings = self._process_cycle(a2c_cycles, self.graph_encoder_a2c, getattr(self, 'rnn_a2c', None))
            a4c_embeddings = self._process_cycle(a4c_cycles, self.graph_encoder_a4c, getattr(self, 'rnn_a4c', None))

        fused_embedding = torch.cat([a2c_embeddings, a4c_embeddings], dim=1)
        return self.classifier(fused_embedding)

    def _process_cycle(self, cycles, graph_encoder, rnn):
        device = next(self.parameters()).device
        non_empty_cycles = [cycle for cycle in cycles if cycle]
        
        if self.use_rnn:
            output_dim = rnn.hidden_size
        else:
            output_dim = self.graph_out_dim

        if not non_empty_cycles:
            return torch.zeros(len(cycles), output_dim, device=device)

        lengths = [len(cycle) for cycle in non_empty_cycles]
        all_frames = [frame for cycle in non_empty_cycles for frame in cycle]
        batched_frames = Batch.from_data_list(all_frames).to(device)
        frame_embeddings = graph_encoder(batched_frames.x, batched_frames.edge_index, batched_frames.batch)
        
        sequences = torch.split(frame_embeddings, lengths)
        
        if self.use_rnn:
            packed_sequences = pack_sequence(sequences, enforce_sorted=False)
            _, hidden = rnn(packed_sequences)
            cycle_embeddings = hidden[-1]
        else:
            mean_embeddings = [torch.mean(seq, dim=0) for seq in sequences]
            cycle_embeddings = torch.stack(mean_embeddings)

        final_embeddings = torch.zeros(len(cycles), output_dim, device=device)
        non_empty_indices = [i for i, cycle in enumerate(cycles) if cycle]
        final_embeddings[non_empty_indices] = cycle_embeddings
        return final_embeddings

# --- Main Execution ---
def checkpoint_model_config(p):
    return dict(graph_in_dim=NUM_NODE_FEATURES, graph_hidden_dim=32,
                graph_out_dim=p['graph_out_dim'], rnn_hidden_dim=p['rnn_hidden_dim'],
                num_rnn_layers=2, dropout_rate=p['dropout_rate'],
                shared_gnn_encoder=p['shared_gnn_encoder'], use_rnn=p['use_rnn'])


def collate_training_batch(batch):
    a2c, a4c, labels = zip(*batch)
    return list(a2c), list(a4c), torch.stack(labels)


def main(seed=42):
    global RESULTS_DIR, FORMATTED_RESULTS_FILE_PATH
    model_factory = lambda p: SpatioTemporalGNN(**checkpoint_model_config(p))
    dataset_factory = EchoCycleDataset
    output = run_neural_experiment(globals(), 'gnn', model_factory,
                                   dataset_factory, collate_training_batch, seed)
    RESULTS_DIR = str(output)
    FORMATTED_RESULTS_FILE_PATH = str(output / 'gnn3.txt')
    return output


if __name__ == "__main__":
    run_cli(main)
