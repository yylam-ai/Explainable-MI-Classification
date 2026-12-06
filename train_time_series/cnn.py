if __package__:
    from .training import EarlyStopping, run_cli, run_neural_experiment
else:
    from training import EarlyStopping, run_cli, run_neural_experiment

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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

EPOCHS = 100
N_FOLDS = 5
PATIENCE = 20

PART_KEYS = [
    'left_part_2', 'left_part_3', 'left_part_4',
    'right_part_2', 'right_part_3', 'right_part_4'
]

NUM_PARTS = len(PART_KEYS) # This will be the "height" of our image
MAX_SEQ_LEN = 100          # We need to pad/truncate sequences to a fixed length for the CNN

# <-- MODIFIED: Added temporal summary feature configuration, same as in gnn.py
USE_TEMPORAL_SUMMARY_FEATURES = True
NUM_BASE_FEATURES = 9      # The original number of features per part
NUM_FEATURES = NUM_BASE_FEATURES * 3 if USE_TEMPORAL_SUMMARY_FEATURES else NUM_BASE_FEATURES
print(f"Using temporal summary features: {USE_TEMPORAL_SUMMARY_FEATURES}")
print(f"Number of features (CNN channels): {NUM_FEATURES}")


DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

param_grid = {
    'learning_rate': [1e-3, 1e-4],
    'batch_size': [32, 64],
    'num_filters': [32, 64],
    'kernel_size': [3, 5],
    'dropout_rate': [0.5, 0.7],
    'weight_decay': [1e-5, 1e-4],
    'shared_cnn_encoder': [True],
    'use_sampler': [False],
    'use_scaler': [True]
}

RESULTS_DIR = "output_time_series_clean"
FORMATTED_RESULTS_FILE_PATH = os.path.join(RESULTS_DIR, "cnn.txt") 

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
            
            fold_results = results_df[results_df['fold'] == fold_num]
            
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
        for a2c_images, a4c_images, labels in loader:
            a2c_images, a4c_images, labels = a2c_images.to(DEVICE), a4c_images.to(DEVICE), labels.to(DEVICE).unsqueeze(1)
            all_labels.append(labels.cpu())
            if is_training: optimizer.zero_grad()
            out = model(a2c_images, a4c_images)
            loss = criterion(out, labels)
            if is_training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            all_preds.append(torch.sigmoid(out).detach().cpu())
    avg_loss = total_loss / len(loader)
    all_labels = torch.cat(all_labels).squeeze()
    all_preds = torch.cat(all_preds).squeeze()
    metrics = calculate_metrics(all_labels, all_preds)
    if return_predictions:
        return avg_loss, metrics, all_preds.numpy()
    return avg_loss, metrics

# --- Dataset ---
class EchoImageDataset(Dataset):
    def __init__(self, df, feature_data):
        self.df = df
        self.feature_data = feature_data

    def __len__(self):
        return len(self.df)

    # <-- MODIFIED: This entire function is updated to handle temporal summary features
    def _get_cycle_image(self, subject_id, view_type):
        try:
            subject_data = self.feature_data[view_type][subject_id]
            
            # Check if data for all parts is present and non-empty
            if not all(key in subject_data and subject_data[key].shape[0] > 0 for key in PART_KEYS):
                return torch.zeros((NUM_FEATURES, NUM_PARTS, MAX_SEQ_LEN), dtype=torch.float)

            # --- Temporal Summary Feature Calculation ---
            summary_stats = {}
            if USE_TEMPORAL_SUMMARY_FEATURES:
                for key in PART_KEYS:
                    time_series_data = subject_data[key]
                    mean_features = np.mean(time_series_data, axis=0)
                    std_features = np.std(time_series_data, axis=0)
                    summary_stats[key] = np.concatenate((mean_features, std_features))

            # --- Combine Instantaneous and Summary Features ---
            combined_part_features = []
            for key in PART_KEYS:
                instantaneous_features = subject_data[key]
                if USE_TEMPORAL_SUMMARY_FEATURES:
                    summary_vec = summary_stats[key]
                    # Tile the summary vector to match the sequence length
                    tiled_summary = np.tile(summary_vec, (instantaneous_features.shape[0], 1))
                    # Concatenate along the feature axis
                    combined_features = np.concatenate((instantaneous_features, tiled_summary), axis=1)
                    combined_part_features.append(combined_features)
                else:
                    combined_part_features.append(instantaneous_features)
            
            num_frames = combined_part_features[0].shape[0]
            
            # Stack features from all parts: shape becomes (num_parts, seq_len, num_features)
            stacked_data = np.stack(combined_part_features, axis=0)
            
            # Transpose to get (num_features, num_parts, seq_len) which is (channels, height, width)
            image_data = np.transpose(stacked_data, (2, 0, 1))
            
            # Pad or truncate the sequence length
            padded_image = np.zeros((NUM_FEATURES, NUM_PARTS, MAX_SEQ_LEN))
            seq_len = min(num_frames, MAX_SEQ_LEN)
            padded_image[:, :, :seq_len] = image_data[:, :, :seq_len]
            
            return torch.tensor(padded_image, dtype=torch.float)
            
        except KeyError:
            return torch.zeros((NUM_FEATURES, NUM_PARTS, MAX_SEQ_LEN), dtype=torch.float)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        subject_id, label = row['SubjectID'], torch.tensor(row['MI_Label'], dtype=torch.float)
        a2c_image = self._get_cycle_image(subject_id, 'A2C')
        a4c_image = self._get_cycle_image(subject_id, 'A4C')
        return a2c_image, a4c_image, label

# --- Model Classes (Unchanged) ---
class CNNEncoder(nn.Module):
    def __init__(self, in_channels, num_filters=32, kernel_size=3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels, num_filters, kernel_size=(1, kernel_size), padding=(0, padding)),
            nn.BatchNorm2d(num_filters),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2))
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(num_filters, num_filters * 2, kernel_size=(1, kernel_size), padding=(0, padding)),
            nn.BatchNorm2d(num_filters * 2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2))
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((NUM_PARTS, 1))

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.adaptive_pool(x)
        return x

class SpatioTemporalCNN(nn.Module):
    def __init__(self, num_features, num_parts, num_filters, kernel_size, dropout_rate, shared_cnn_encoder=False):
        super().__init__()
        self.shared_cnn_encoder = shared_cnn_encoder

        if self.shared_cnn_encoder:
            self.cnn_encoder = CNNEncoder(in_channels=num_features, num_filters=num_filters, kernel_size=kernel_size)
        else:
            self.cnn_encoder_a2c = CNNEncoder(in_channels=num_features, num_filters=num_filters, kernel_size=kernel_size)
            self.cnn_encoder_a4c = CNNEncoder(in_channels=num_features, num_filters=num_filters, kernel_size=kernel_size)

        flattened_size = (num_filters * 2) * num_parts
        
        self.classifier = nn.Sequential(
            nn.Linear(flattened_size * 2, flattened_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(flattened_size, 1)
        )

    def forward(self, a2c_image, a4c_image):
        if self.shared_cnn_encoder:
            a2c_features = self.cnn_encoder(a2c_image)
            a4c_features = self.cnn_encoder(a4c_image)
        else:
            a2c_features = self.cnn_encoder_a2c(a2c_image)
            a4c_features = self.cnn_encoder_a4c(a4c_image)
        
        a2c_flat = torch.flatten(a2c_features, 1)
        a4c_flat = torch.flatten(a4c_features, 1)

        fused_embedding = torch.cat([a2c_flat, a4c_flat], dim=1)
        return self.classifier(fused_embedding)

# --- Main Execution (Unchanged, but will now use the new NUM_FEATURES) ---
def checkpoint_model_config(p):
    return dict(num_features=NUM_FEATURES, num_parts=NUM_PARTS,
                num_filters=p['num_filters'], kernel_size=p['kernel_size'],
                dropout_rate=p['dropout_rate'], shared_cnn_encoder=p['shared_cnn_encoder'])


def collate_training_batch(batch):
    a2c, a4c, labels = zip(*batch)
    return torch.stack(a2c), torch.stack(a4c), torch.stack(labels)


def main(seed=42):
    global RESULTS_DIR, FORMATTED_RESULTS_FILE_PATH
    model_factory = lambda p: SpatioTemporalCNN(**checkpoint_model_config(p))
    dataset_factory = EchoImageDataset
    output = run_neural_experiment(globals(), 'cnn', model_factory,
                                   dataset_factory, collate_training_batch, seed)
    RESULTS_DIR = str(output)
    FORMATTED_RESULTS_FILE_PATH = str(output / 'cnn.txt')
    return output


if __name__ == "__main__":
    run_cli(main)
