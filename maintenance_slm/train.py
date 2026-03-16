"""Training and evaluation pipeline for the maintenance prediction model."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_generator import generate_maintenance_data
from .model import MaintenancePredictionModel
from .preprocessing import FEATURE_COLUMNS, load_and_split


def train_and_evaluate(
    n_samples: int = 5000,
    algorithm: str = "gradient_boosting",
    save_dir: str = "models",
) -> dict:
    """Full training pipeline: generate data, train, evaluate, and save.

    Args:
        n_samples: Number of synthetic samples to generate.
        algorithm: Algorithm name (gradient_boosting, random_forest, logistic_regression).
        save_dir: Directory to save trained model artifacts.

    Returns:
        Dict containing metrics, feature importances, and save path.
    """
    print(f"Generating {n_samples} synthetic maintenance records...")
    df = generate_maintenance_data(n_samples=n_samples)
    print(f"  Class distribution: {dict(df['maintenance_required'].value_counts())}")

    print("Splitting and scaling data...")
    X_train, X_test, y_train, y_test, scaler = load_and_split(df)

    print(f"Training {algorithm} model...")
    model = MaintenancePredictionModel(algorithm=algorithm)
    model.train(X_train, y_train, scaler)

    print("Evaluating model...")
    metrics = model.evaluate(X_test, y_test)

    print("\n--- Evaluation Results ---")
    print(f"  Accuracy:  {metrics['accuracy']}")
    print(f"  Precision: {metrics['precision']}")
    print(f"  Recall:    {metrics['recall']}")
    print(f"  F1 Score:  {metrics['f1_score']}")
    print(f"  ROC AUC:   {metrics['roc_auc']}")
    print(f"\nConfusion Matrix:\n{np.array(metrics['confusion_matrix'])}")
    print(f"\n{metrics['classification_report']}")

    importances = model.feature_importance()
    if importances:
        print("Feature Importances:")
        for feat, imp in importances.items():
            bar = "#" * int(imp * 50)
            print(f"  {feat:25s} {imp:.4f} {bar}")

    save_path = model.save(save_dir)
    print(f"\nModel saved to: {save_path}")

    _save_plots(metrics, importances, save_dir)

    return {
        "metrics": metrics,
        "feature_importances": importances,
        "save_path": save_path,
    }


def compare_algorithms(n_samples: int = 5000) -> dict:
    """Train all available algorithms and compare their performance."""
    df = generate_maintenance_data(n_samples=n_samples)
    X_train, X_test, y_train, y_test, scaler = load_and_split(df)

    results = {}
    for algo_name in MaintenancePredictionModel.ALGORITHMS:
        print(f"\nTraining {algo_name}...")
        model = MaintenancePredictionModel(algorithm=algo_name)
        model.train(X_train, y_train, scaler)
        metrics = model.evaluate(X_test, y_test)
        results[algo_name] = metrics
        print(f"  F1={metrics['f1_score']}  AUC={metrics['roc_auc']}")

    print("\n--- Algorithm Comparison ---")
    print(f"{'Algorithm':25s} {'Accuracy':>10s} {'F1':>10s} {'AUC':>10s}")
    print("-" * 57)
    for name, m in results.items():
        print(f"{name:25s} {m['accuracy']:>10.4f} {m['f1_score']:>10.4f} {m['roc_auc']:>10.4f}")

    return results


def _save_plots(metrics: dict, importances: dict, save_dir: str):
    """Save evaluation plots to the model directory."""
    os.makedirs(save_dir, exist_ok=True)

    # Confusion matrix plot
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Maintenance", "Maintenance"])
    ax.set_yticklabels(["No Maintenance", "Maintenance"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # Feature importance plot
    if importances:
        names = list(importances.keys())
        values = list(importances.values())
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(names[::-1], values[::-1], color="steelblue")
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importances")
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "feature_importances.png"), dpi=150)
        plt.close(fig)
