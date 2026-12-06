if __package__:
    from .training import run_cli
    from .rocket_training import run_rocket_experiment
else:
    from training import run_cli
    from rocket_training import run_rocket_experiment

import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
import torch
import os
import pprint

# Scikit-learn imports for the classifier part
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, ParameterGrid
from tsai.models.MultiRocketPlus import MultiRocketFeaturesPlus


# --- Configuration ---
DATA_CSV_PATH = "DataSplits/gnn_temporal_data_part_features/synchronized_temporal_gnn_data_5fold.csv"
FEATURE_PICKLE_PATH = "DataSplits/gnn_temporal_data_part_features/temporal_geometric_part_features.pkl"
RESULTS_DIR = "output_time_series_clean"

# <-- MODIFIED: Changed filename to avoid overwriting old results, as requested in original file -->
FORMATTED_RESULTS_FILE_PATH = os.path.join(RESULTS_DIR, "multirocket.txt")
N_FOLDS = 5
RANDOM_STATE = 42

# <-- COPIED FROM minirocket.py: This entire block ensures identical feature setup -->
# Define the order of parts to ensure consistent feature concatenation
PART_KEYS = [
    'left_part_2', 'left_part_3', 'left_part_4',
    'right_part_2', 'right_part_3', 'right_part_4'
]
NUM_BASE_FEATURES = 9

# Add a flag and logic to control the new feature engineering
USE_TEMPORAL_SUMMARY_FEATURES = True
# If using summary features, the new dimension is base + mean + std
NUM_PART_FEATURES = NUM_BASE_FEATURES * 3 if USE_TEMPORAL_SUMMARY_FEATURES else NUM_BASE_FEATURES
NUM_FEATURES = len(PART_KEYS) * NUM_PART_FEATURES
print(f"Using temporal summary features: {USE_TEMPORAL_SUMMARY_FEATURES}")
print(f"Number of base features per part: {NUM_BASE_FEATURES}")
print(f"Number of total features per time step: {NUM_FEATURES}")
# <-- END COPIED BLOCK -->


# --- PyTorch Configuration ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


# --- MODIFIED: Hyperparameter Grid (similar to reference.py) ---
param_grid = {
    'multirocket__num_kernels': [1000, 2500, 5000],
    'logisticregression__C': [0.01, 0.1, 1, 10],
    'logisticregression__penalty': ['l1', 'l2'],
    'batch_size': [16, 32]
}

# --- MODIFIED: Metrics Configuration (similar to reference.py) ---
PRIMARY_METRIC = 'f1_score'
ALL_METRICS = ['auc', 'pr_auc', 'accuracy', 'sensitivity', 'f1_score', 'precision', 'specificity', 'f2_score']


# --- Helper Functions ---

def pad_sequences(sequences, max_len, pad_value=0.0):
    """Pads a list of sequences to a maximum length."""
    num_features = sequences[0].shape[0] if sequences else 0
    padded = np.full((len(sequences), num_features, max_len), pad_value, dtype=np.float32)
    for i, seq in enumerate(sequences):
        seq_len = min(seq.shape[1], max_len)
        padded[i, :, :seq_len] = seq[:, :seq_len]
    return padded

def calculate_metrics(y_true, y_prob, threshold=0.5):
    """Calculates classification metrics from numpy arrays."""
    try: auc = roc_auc_score(y_true, y_prob)
    except ValueError: auc = 0.5
    try: pr_auc = average_precision_score(y_true, y_prob)
    except ValueError: pr_auc = np.sum(y_true) / len(y_true) if len(y_true) > 0 else 0
    
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0 # Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1_score_val = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    beta = 2
    f2_score = (1 + beta**2) * (precision * sensitivity) / ((beta**2 * precision) + sensitivity) if ((beta**2 * precision) + sensitivity) > 0 else 0.0

    return {
        "auc": auc, "pr_auc": pr_auc, "accuracy": accuracy, "sensitivity": sensitivity, 
        "specificity": specificity, "precision": precision, "f1_score": f1_score_val,
        "f2_score": f2_score, "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }

def extract_features_in_batches(feature_extractor, data_tensor, batch_size, device):
    """Extracts features from a large dataset in batches to avoid GPU memory errors."""
    feature_extractor.eval()
    all_features = []
    with torch.no_grad():
        for i in range(0, len(data_tensor), batch_size):
            batch = data_tensor[i:i+batch_size].to(device)
            features = feature_extractor(batch)
            all_features.append(features.cpu())
    return torch.cat(all_features, dim=0)

# Report the validation-selected winner.
def save_formatted_results(results_df, filepath):
    """Saves the results in a human-readable, formatted text file, matching the reference."""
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


# --- Main Execution ---
def main(seed=42):
    global RESULTS_DIR, FORMATTED_RESULTS_FILE_PATH
    output = run_rocket_experiment(globals(), 'multirocket', MultiRocketFeaturesPlus, seed)
    RESULTS_DIR = str(output)
    FORMATTED_RESULTS_FILE_PATH = str(output / 'multirocket.txt')
    return output


if __name__ == "__main__":
    run_cli(main)
