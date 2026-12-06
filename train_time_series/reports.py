"""Human-readable fold reports shared by all clean models."""

import os
from pathlib import Path
import pprint


def architecture(result):
    return result.get("architecture") or result.get("net") or (
        f"{result.get('model_name', 'Model')}: {result.get('model_config', result['best_params'])}"
    )


def write_results_report(results, path):
    """Write completed folds and their overall winner using zero-based log fold labels."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for result in sorted(results, key=lambda row: int(row["fold"])):
            stream.write(f"\n\n----------FOLD {int(result['fold']) - 1}-------------\n\n")
            stream.write(
                f"\n--- Best Model for Fold (selected by validation F1; Test Accuracy: {result['test_accuracy']:.4f}, "
                f"Test F1: {result['test_f1_score']:.4f}) ---\n"
            )
            tn, fp, fn, tp = (int(result[f"test_{key}"]) for key in ("tn", "fp", "fn", "tp"))
            stream.write(f"Confusion Matrix :[[{tn} {fp}]\n [{fn} {tp}]]\n\n")
            stream.write(
                f"Optimized on Validation Set for: {result['validation_metric'].upper()} "
                f"(Val Score: {result['val_score']:.4f})\n"
            )
            stream.write("Classifier and preprocessing fitted on training subjects only.\n")
            stream.write(f"Random seed: {result['seed']}\n")
            # Derive F2 from the confusion matrix when it was not recorded separately.
            denominator = 5 * tp + 4 * fn + fp
            f2 = result.get("test_f2_score", 5 * tp / denominator if denominator else 0.0)
            for label, value in (
                ("Sensitivity", result["test_sensitivity"]),
                ("Specificity", result["test_specificity"]),
                ("Precision", result["test_precision"]),
                ("F1-Score", result["test_f1_score"]),
                ("F2-Score", f2),
                ("Accuracy", result["test_accuracy"]),
            ):
                stream.write(f"{label}:{value * 100:.4f}\n")
            stream.write(f"AUC:{result['test_auc']:.4f}\n")
            stream.write(f"PR-AUC:{result['test_pr_auc']:.4f}\n")
            stream.write(f"Model Architecture: {architecture(result)}\n")
            stream.write(f"Best Training Parameters: {result['best_params']}\n\n")
        if results:
            best = max(results, key=lambda row: row["val_score"])
            stream.write("\n\n==================== OVERALL BEST MODEL HYPERPARAMETERS ====================\n")
            stream.write(
                f"(From Fold {int(best['fold']) - 1}, selected by highest validation F1-score)\n\n"
            )
            stream.write(f"--- Model Architecture ---\n{architecture(best)}\n\n")
            stream.write(f"--- Training Hyperparameters ---\n{pprint.pformat(best['best_params'])}\n")
        else:
            stream.write("No completed folds to display.\n")
    os.replace(temporary, path)
