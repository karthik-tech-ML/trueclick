"""
End-to-end feature engineering pipeline.

Takes raw Phase 1 DataFrame, runs all 5 feature modules, selects
final columns, handles missing values, and returns ML-ready arrays.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.features.temporal_features import engineer_temporal_features
from src.features.user_agent_features import engineer_user_agent_features
from src.features.email_quality_features import engineer_email_quality_features
from src.features.behavioral_features import engineer_behavioral_features
from src.features.campaign_features import engineer_campaign_features


# Features we'll actually feed to the model.
# Excludes identifiers, raw strings, and target columns.
NUMERIC_FEATURES = [
    # Temporal (13)
    "time_to_click_seconds",
    "log_time_to_click",
    "click_velocity_numeric",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_night_hours",
    "is_early_morning",
    "is_late_responder",
    "is_first_24_hours",
    "normalized_campaign_day",
    "time_since_send_hours",
    # User agent (7 numeric)
    "ua_length",
    "is_mobile_ua",
    "is_desktop_ua",
    "is_bot_ua",
    "has_old_browser",
    "ua_word_count",
    "ua_has_version",
    "ua_suspicious_keywords",
    # Email quality (8)
    "domain_is_free",
    "domain_is_disposable",
    "domain_is_corporate",
    "email_local_length",
    "email_has_numbers",
    "email_has_dots",
    "email_has_underscore",
    "email_entropy",
    "is_honeypot_pattern",
    "email_randomness_score",
    # Behavioral (18)
    "user_total_events",
    "user_total_campaigns",
    "user_engagement_rate",
    "user_avg_time_to_click",
    "user_median_time_to_click",
    "user_std_time_to_click",
    "user_min_time_to_click",
    "user_max_time_to_click",
    "user_device_diversity",
    "user_device_consistency",
    "user_hour_diversity",
    "user_weekend_ratio",
    "user_business_hours_ratio",
    "user_night_hours_ratio",
    "user_days_active",
    "user_avg_events_per_day",
    "user_temporal_consistency",
    # Campaign (7)
    "campaign_sequence_number",
    "campaign_week_number",
    "campaign_day_of_week",
    "days_since_last_campaign",
    "is_first_campaign_for_user",
    "campaign_engagement_rate",
    "user_rank_in_campaign",
]

# Categorical features that get label-encoded
CATEGORICAL_FEATURES = [
    "browser_family",
    "os_family",
    "click_velocity_category",
    "device_type",
    "email_client",
]

# Phase 1 columns we keep for analysis but don't feed to model
PASSTHROUGH_COLUMNS = [
    "event_id", "email_address", "email_hash", "campaign_id",
    "send_timestamp", "event_timestamp", "is_valid", "traffic_type",
    "is_weekend", "is_business_hours",
]


class TrueClickFeatureEngine:
    """
    Runs all feature engineering, returns X/y ready for XGBoost.

    fit_transform() learns label encoders from training data.
    transform() applies them to new data (test set, production).

    Example:
        engine = TrueClickFeatureEngine()
        X_train, y_train, df_enriched = engine.fit_transform(train_df)
        X_test = engine.transform(test_df)
    """

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.feature_names: list[str] = []
        self._fitted = False

    def _run_feature_modules(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run all 5 feature engineering modules in sequence."""
        df = engineer_temporal_features(df)
        df = engineer_user_agent_features(df)
        df = engineer_email_quality_features(df)
        df = engineer_behavioral_features(df)
        df = engineer_campaign_features(df)
        return df

    def fit_transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Engineer features and fit label encoders.

        Returns:
            X: feature matrix (n_samples, n_features)
            y: labels (n_samples,) where 1=valid, 0=invalid
            df_enriched: full DataFrame with all features (for analysis)
        """
        df = self._run_feature_modules(df)

        # Fit + transform categorical columns
        for col in CATEGORICAL_FEATURES:
            le = LabelEncoder()
            df[col + "_encoded"] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        encoded_cat_cols = [c + "_encoded" for c in CATEGORICAL_FEATURES]
        all_feature_cols = NUMERIC_FEATURES + encoded_cat_cols
        self.feature_names = all_feature_cols
        self._fitted = True

        # Build X matrix, fill any remaining NaNs
        X = df[all_feature_cols].fillna(0).values.astype(np.float32)
        y = df["is_valid"].astype(int).values

        return X, y, df

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """
        Transform new data using fitted encoders.
        Unseen categories map to a fallback value.
        """
        if not self._fitted:
            raise RuntimeError("Call fit_transform() first")

        df = self._run_feature_modules(df)

        for col in CATEGORICAL_FEATURES:
            le = self.label_encoders[col]
            # Handle unseen categories: map to 'Unknown' or first class
            df[col + "_encoded"] = df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )

        X = df[self.feature_names].fillna(0).values.astype(np.float32)
        return X, df

    def get_feature_names(self) -> list[str]:
        return self.feature_names

    def save_feature_names(self, filepath: str | Path):
        with open(filepath, "w") as f:
            json.dump(self.feature_names, f, indent=2)
