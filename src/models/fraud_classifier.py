"""
XGBoost binary classifier for invalid click detection.

Wraps XGBClassifier with train/predict/save/load and
optional early stopping on a validation set.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier


DEFAULT_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.7,
    min_child_weight=5,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="auc",
    scale_pos_weight=3,
    random_state=42,
    n_jobs=-1,
)


class TrueClickClassifier:
    """
    XGBoost invalid click detector.

    Trained on timing + behavioral patterns. Outputs probability
    that an engagement event is valid (1=human, 0=invalid).

    Example:
        clf = TrueClickClassifier()
        history = clf.train(X_train, y_train, X_val, y_val)
        probas = clf.predict_proba(X_test)
    """

    def __init__(self, **override_params):
        params = {**DEFAULT_PARAMS, **override_params}
        self.model = XGBClassifier(**params)
        self.feature_names: list[str] | None = None
        self.history: dict | None = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
        early_stopping_rounds: int = 20,
    ) -> dict:
        """
        Train with optional validation set for early stopping.

        Returns evals_result dict for plotting learning curves.
        """
        self.feature_names = feature_names

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_train, y_train), (X_val, y_val)]
            self.model.set_params(early_stopping_rounds=early_stopping_rounds)
        else:
            fit_params["eval_set"] = [(X_train, y_train)]

        self.model.fit(X_train, y_train, verbose=False, **fit_params)
        self.history = self.model.evals_result()
        return self.history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(valid) for each event. Shape (n_samples,)."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Binary prediction: 1=valid, 0=invalid."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def get_feature_importance(self, importance_type: str = "gain") -> dict:
        """Feature name → importance score."""
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        if self.feature_names:
            # XGBoost uses f0, f1... internally; map to real names
            mapped = {}
            for key, val in scores.items():
                idx = int(key.replace("f", ""))
                if idx < len(self.feature_names):
                    mapped[self.feature_names[idx]] = val
                else:
                    mapped[key] = val
            return dict(sorted(mapped.items(), key=lambda x: x[1], reverse=True))
        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def save(self, filepath: str | Path):
        """
        Save model + metadata. Uses joblib for the sklearn wrapper
        (avoids xgboost version compatibility headaches), plus a
        JSON sidecar for human-readable metadata.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Joblib for the actual model (preserves full sklearn state)
        model_path = filepath.with_suffix(".joblib")
        joblib.dump(self.model, model_path)

        # JSON sidecar for metadata (readable without loading model)
        meta = {
            "feature_names": self.feature_names,
            "n_features": len(self.feature_names) if self.feature_names else 0,
            "params": self.model.get_params(),
        }
        meta_path = filepath.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)

    @classmethod
    def load(cls, filepath: str | Path) -> "TrueClickClassifier":
        """Load trained model from disk."""
        filepath = Path(filepath)

        instance = cls.__new__(cls)
        instance.history = None

        # Load sklearn-wrapped model via joblib
        model_path = filepath.with_suffix(".joblib")
        instance.model = joblib.load(model_path)

        # Load metadata sidecar
        meta_path = filepath.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            instance.feature_names = meta.get("feature_names")
        else:
            instance.feature_names = None

        return instance
