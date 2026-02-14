"""
Model evaluation and explainability. Generates all metrics,
plots, and SHAP analysis for the trained classifier.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for notebook/script use
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sns.set_style("whitegrid")


class ModelEvaluator:
    """
    Full evaluation suite: metrics, curves, SHAP, per-type breakdown.

    Initialize with model predictions, then call individual methods
    or generate_full_report() for everything at once.
    """

    def __init__(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str],
    ):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.feature_names = feature_names
        self.y_proba = model.predict_proba(X_test)
        self._shap_values = None
        self._optimal_threshold = None

    @property
    def optimal_threshold(self) -> float:
        """Find threshold that maximizes F1. Cached."""
        if self._optimal_threshold is None:
            best_f1, best_t = 0, 0.5
            for t in np.arange(0.05, 0.95, 0.01):
                preds = (self.y_proba >= t).astype(int)
                f1 = f1_score(self.y_test, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1, best_t = f1, t
            self._optimal_threshold = float(best_t)
        return self._optimal_threshold

    def calculate_metrics(self, threshold: float | None = None) -> dict:
        """All classification metrics. Uses optimal threshold if not specified."""
        if threshold is None:
            threshold = self.optimal_threshold
        y_pred = (self.y_proba >= threshold).astype(int)

        # ROC + PR AUC
        roc = roc_auc_score(self.y_test, self.y_proba)
        prec_arr, rec_arr, _ = precision_recall_curve(self.y_test, self.y_proba)
        pr_auc = auc(rec_arr, prec_arr)

        # Precision @ 90% recall
        p_at_90r = self._precision_at_recall(0.90)
        # Recall @ 95% precision
        r_at_95p = self._recall_at_precision(0.95)

        return {
            "roc_auc": roc,
            "pr_auc": pr_auc,
            "f1": f1_score(self.y_test, y_pred),
            "precision": precision_score(self.y_test, y_pred),
            "recall": recall_score(self.y_test, y_pred),
            "threshold": threshold,
            "precision_at_90_recall": p_at_90r,
            "recall_at_95_precision": r_at_95p,
        }

    def _precision_at_recall(self, target_recall: float) -> float:
        prec, rec, _ = precision_recall_curve(self.y_test, self.y_proba)
        # Find where recall >= target
        valid = rec >= target_recall
        if valid.any():
            return float(prec[valid].max())
        return 0.0

    def _recall_at_precision(self, target_precision: float) -> float:
        prec, rec, _ = precision_recall_curve(self.y_test, self.y_proba)
        valid = prec >= target_precision
        if valid.any():
            return float(rec[valid].max())
        return 0.0

    def plot_roc_curve(self, save_path: str | Path):
        fpr, tpr, _ = roc_curve(self.y_test, self.y_proba)
        roc = roc_auc_score(self.y_test, self.y_proba)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(fpr, tpr, color="#2ecc71", linewidth=2, label=f"ROC (AUC = {roc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend(fontsize=12)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_precision_recall_curve(self, save_path: str | Path):
        prec, rec, _ = precision_recall_curve(self.y_test, self.y_proba)
        pr_auc_val = auc(rec, prec)
        baseline = self.y_test.mean()

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(rec, prec, color="#3498db", linewidth=2, label=f"PR (AP = {pr_auc_val:.4f})")
        ax.axhline(y=baseline, color="gray", linestyle="--", alpha=0.5,
                    label=f"Baseline ({baseline:.2f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve")
        ax.legend(fontsize=12)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_confusion_matrix(self, save_path: str | Path, threshold: float | None = None):
        if threshold is None:
            threshold = self.optimal_threshold
        y_pred = (self.y_proba >= threshold).astype(int)
        cm = confusion_matrix(self.y_test, y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt=",d", cmap="Blues", ax=ax,
            xticklabels=["Invalid", "Valid"],
            yticklabels=["Invalid", "Valid"],
        )
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        ax.set_title(f"Confusion Matrix (threshold={threshold})")

        # Add percentage annotations
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / total * 100
                ax.text(j + 0.5, i + 0.7, f"({pct:.1f}%)",
                        ha="center", va="center", fontsize=10, color="gray")

        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_feature_importance(self, save_path: str | Path, top_n: int = 20):
        importance = self.model.get_feature_importance()
        top = dict(list(importance.items())[:top_n])

        fig, ax = plt.subplots(figsize=(10, 8))
        names = list(top.keys())[::-1]
        values = list(top.values())[::-1]
        ax.barh(names, values, color="#3498db", alpha=0.8)
        ax.set_xlabel("Importance (gain)")
        ax.set_title(f"Top {top_n} Feature Importance")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _get_shap_values(self):
        """Compute SHAP values (cached)."""
        if self._shap_values is None:
            explainer = shap.TreeExplainer(self.model.model)
            self._shap_values = explainer(self.X_test)
        return self._shap_values

    def plot_shap_summary(self, save_path: str | Path, top_n: int = 20):
        shap_values = self._get_shap_values()

        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, self.X_test, feature_names=self.feature_names,
            max_display=top_n, show=False,
        )
        plt.title("SHAP Feature Impact")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_shap_dependence(self, save_path: str | Path, feature_name: str):
        shap_values = self._get_shap_values()
        if feature_name not in self.feature_names:
            raise ValueError(f"{feature_name} not in feature list")

        idx = self.feature_names.index(feature_name)

        fig = plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            idx, shap_values.values, self.X_test,
            feature_names=self.feature_names, show=False,
        )
        plt.title(f"SHAP Dependence: {feature_name}")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_threshold_analysis(self, save_path: str | Path):
        thresholds = np.arange(0.1, 0.95, 0.05)
        precisions, recalls, f1s = [], [], []

        for t in thresholds:
            y_pred = (self.y_proba >= t).astype(int)
            precisions.append(precision_score(self.y_test, y_pred, zero_division=0))
            recalls.append(recall_score(self.y_test, y_pred, zero_division=0))
            f1s.append(f1_score(self.y_test, y_pred, zero_division=0))

        best_f1_idx = np.argmax(f1s)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(thresholds, precisions, "b-", linewidth=2, label="Precision")
        ax.plot(thresholds, recalls, "g-", linewidth=2, label="Recall")
        ax.plot(thresholds, f1s, "r-", linewidth=2, label="F1")
        ax.axvline(thresholds[best_f1_idx], color="red", linestyle="--", alpha=0.5,
                    label=f"Best F1={f1s[best_f1_idx]:.3f} @ {thresholds[best_f1_idx]:.2f}")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_title("Threshold Analysis")
        ax.legend(fontsize=11)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_learning_curves(self, save_path: str | Path, history: dict):
        """Plot training vs validation AUC over boosting rounds."""
        fig, ax = plt.subplots(figsize=(10, 6))

        keys = list(history.keys())
        train_key = keys[0]
        train_auc = history[train_key]["auc"]
        ax.plot(train_auc, label="Train AUC", color="#2ecc71", linewidth=2)

        if len(keys) > 1:
            val_key = keys[1]
            val_auc = history[val_key]["auc"]
            ax.plot(val_auc, label="Validation AUC", color="#e74c3c", linewidth=2)

        ax.set_xlabel("Boosting Round")
        ax.set_ylabel("AUC")
        ax.set_title("Learning Curves")
        ax.legend(fontsize=12)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def evaluate_by_traffic_type(self, traffic_types: np.ndarray, threshold: float | None = None) -> pd.DataFrame:
        """
        Per-traffic-type precision/recall breakdown.
        traffic_types: array of traffic_type strings aligned with X_test.
        """
        if threshold is None:
            threshold = self.optimal_threshold
        y_pred = (self.y_proba >= threshold).astype(int)

        rows = []
        for ttype in sorted(set(traffic_types)):
            mask = traffic_types == ttype
            if mask.sum() == 0:
                continue
            y_t = self.y_test[mask]
            y_p = y_pred[mask]

            rows.append({
                "traffic_type": ttype,
                "count": int(mask.sum()),
                "actual_valid_pct": float(y_t.mean() * 100),
                "predicted_valid_pct": float(y_p.mean() * 100),
                "precision": float(precision_score(y_t, y_p, zero_division=0)),
                "recall": float(recall_score(y_t, y_p, zero_division=0)),
                "f1": float(f1_score(y_t, y_p, zero_division=0)),
            })

        return pd.DataFrame(rows)

    def generate_report(self, threshold: float | None = None) -> dict:
        """Full metrics dict for logging/saving."""
        if threshold is None:
            threshold = self.optimal_threshold
        metrics = self.calculate_metrics(threshold)
        y_pred = (self.y_proba >= threshold).astype(int)
        cm = confusion_matrix(self.y_test, y_pred)
        metrics["confusion_matrix"] = cm.tolist()
        metrics["classification_report"] = classification_report(
            self.y_test, y_pred, target_names=["Invalid", "Valid"]
        )
        return metrics
