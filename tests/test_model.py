"""
Tests for the TrueClickClassifier.

Uses a tiny dataset to keep tests fast (<5 seconds).
"""
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.features.feature_pipeline import TrueClickFeatureEngine
from src.models.fraud_classifier import TrueClickClassifier


@pytest.fixture(scope="module")
def trained_model_and_data():
    """Train once on small data, reuse across tests."""
    from src.synthetic_data_generator import EmailEngagementDataGenerator

    gen = EmailEngagementDataGenerator(n_users=200, n_campaigns=3, seed=99)
    df = gen.generate_events()

    engine = TrueClickFeatureEngine()
    X, y, _ = engine.fit_transform(df)
    feature_names = engine.get_feature_names()

    clf = TrueClickClassifier(n_estimators=20, max_depth=3)
    clf.train(X, y, feature_names=feature_names)

    return clf, X, y, feature_names


class TestTraining:
    def test_model_trains(self, trained_model_and_data):
        clf, X, y, _ = trained_model_and_data
        assert clf.model is not None

    def test_predict_proba_range(self, trained_model_and_data):
        clf, X, _, _ = trained_model_and_data
        probas = clf.predict_proba(X)
        assert probas.min() >= 0.0
        assert probas.max() <= 1.0

    def test_predict_binary(self, trained_model_and_data):
        clf, X, _, _ = trained_model_and_data
        preds = clf.predict(X, threshold=0.5)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_custom_threshold(self, trained_model_and_data):
        clf, X, _, _ = trained_model_and_data
        preds_low = clf.predict(X, threshold=0.1)
        preds_high = clf.predict(X, threshold=0.9)
        # Lower threshold → more predicted as valid (1)
        assert preds_low.sum() >= preds_high.sum()


class TestFeatureImportance:
    def test_importance_not_empty(self, trained_model_and_data):
        clf, _, _, _ = trained_model_and_data
        importance = clf.get_feature_importance()
        assert len(importance) > 0

    def test_importance_values_positive(self, trained_model_and_data):
        clf, _, _, _ = trained_model_and_data
        importance = clf.get_feature_importance()
        assert all(v >= 0 for v in importance.values())


class TestSaveLoad:
    def test_save_and_load_preserves_predictions(self, trained_model_and_data):
        clf, X, _, _ = trained_model_and_data
        original_probas = clf.predict_proba(X[:10])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_model.json"
            clf.save(path)

            loaded = TrueClickClassifier.load(path)
            loaded_probas = loaded.predict_proba(X[:10])

        np.testing.assert_array_almost_equal(original_probas, loaded_probas, decimal=6)

    def test_save_creates_metadata(self, trained_model_and_data):
        clf, _, _, _ = trained_model_and_data

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_model"
            clf.save(path)

            meta_path = path.with_suffix(".meta.json")
            model_path = path.with_suffix(".joblib")
            assert meta_path.exists()
            assert model_path.exists()
