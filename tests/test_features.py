"""
Tests for feature engineering pipeline.

Uses a small slice of real generated data to verify shapes,
value ranges, and edge cases.
"""
import numpy as np
import pandas as pd
import pytest

from src.features.temporal_features import engineer_temporal_features
from src.features.user_agent_features import engineer_user_agent_features
from src.features.email_quality_features import engineer_email_quality_features
from src.features.behavioral_features import engineer_behavioral_features
from src.features.campaign_features import engineer_campaign_features
from src.features.feature_pipeline import TrueClickFeatureEngine, NUMERIC_FEATURES, CATEGORICAL_FEATURES


@pytest.fixture(scope="module")
def raw_df():
    """Generate a small dataset for testing."""
    from src.synthetic_data_generator import EmailEngagementDataGenerator
    gen = EmailEngagementDataGenerator(n_users=200, n_campaigns=3, seed=99)
    return gen.generate_events()


# --- Temporal features ---

class TestTemporalFeatures:
    def test_adds_correct_columns(self, raw_df):
        result = engineer_temporal_features(raw_df)
        expected = [
            "time_to_click_seconds", "log_time_to_click", "click_velocity_numeric",
            "hour_sin", "hour_cos", "day_sin", "day_cos",
            "is_night_hours", "is_early_morning",
            "is_late_responder", "is_first_24_hours", "normalized_campaign_day",
        ]
        for col in expected:
            assert col in result.columns, f"Missing: {col}"

    def test_log_transform_no_negatives(self, raw_df):
        result = engineer_temporal_features(raw_df)
        assert (result["log_time_to_click"] >= 0).all()

    def test_log_handles_zero(self):
        """log10(0 + 1) = 0, not -inf"""
        df = pd.DataFrame({"time_to_event_ms": [0], "hour_of_day": [12],
                           "day_of_week": [3], "send_timestamp": [pd.Timestamp("2024-01-01")],
                           "event_timestamp": [pd.Timestamp("2024-01-01")]})
        result = engineer_temporal_features(df)
        assert result["log_time_to_click"].iloc[0] == 0.0

    def test_cyclical_encoding_range(self, raw_df):
        result = engineer_temporal_features(raw_df)
        for col in ["hour_sin", "hour_cos", "day_sin", "day_cos"]:
            assert result[col].between(-1, 1).all(), f"{col} out of [-1, 1]"

    def test_velocity_numeric_values(self, raw_df):
        result = engineer_temporal_features(raw_df)
        assert set(result["click_velocity_numeric"].unique()).issubset({0, 1, 2, 3})


# --- User agent features ---

class TestUserAgentFeatures:
    def test_adds_correct_columns(self, raw_df):
        result = engineer_user_agent_features(raw_df)
        expected = [
            "ua_length", "is_mobile_ua", "is_desktop_ua", "is_bot_ua",
            "browser_family", "os_family", "has_old_browser",
            "ua_word_count", "ua_has_version", "ua_suspicious_keywords",
        ]
        for col in expected:
            assert col in result.columns, f"Missing: {col}"

    def test_handles_empty_ua(self):
        df = pd.DataFrame({"user_agent": ["", None, "   "]})
        result = engineer_user_agent_features(df)
        assert len(result) == 3
        assert result["ua_length"].iloc[1] == 0  # None → ""

    def test_bot_detection(self):
        df = pd.DataFrame({"user_agent": [
            "Googlebot/2.1 (+http://www.google.com/bot.html)",
            "Mozilla/5.0 (iPhone; CPU iPhone OS 17_1)",
        ]})
        result = engineer_user_agent_features(df)
        assert result["is_bot_ua"].iloc[0] == 1
        assert result["is_bot_ua"].iloc[1] == 0

    def test_browser_extraction(self):
        df = pd.DataFrame({"user_agent": [
            "Mozilla/5.0 Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (compatible; MSIE 9.0; Windows NT 6.1; Trident/5.0)",
        ]})
        result = engineer_user_agent_features(df)
        assert result["browser_family"].iloc[0] == "Chrome"
        assert result["browser_family"].iloc[1] == "IE"


# --- Email quality features ---

class TestEmailQualityFeatures:
    def test_adds_correct_columns(self, raw_df):
        result = engineer_email_quality_features(raw_df)
        expected = [
            "domain_is_free", "domain_is_disposable", "domain_is_corporate",
            "email_local_length", "email_has_numbers", "email_has_dots",
            "email_has_underscore", "email_entropy", "is_honeypot_pattern",
            "email_randomness_score",
        ]
        for col in expected:
            assert col in result.columns, f"Missing: {col}"

    def test_entropy_range(self, raw_df):
        result = engineer_email_quality_features(raw_df)
        # Shannon entropy is non-negative
        assert (result["email_entropy"] >= 0).all()

    def test_disposable_detection(self):
        df = pd.DataFrame({
            "email_address": ["test@tempmail.invalid", "test@gmail.invalid"],
            "domain": ["tempmail.invalid", "gmail.invalid"],
        })
        result = engineer_email_quality_features(df)
        assert result["domain_is_disposable"].iloc[0] == 1
        assert result["domain_is_disposable"].iloc[1] == 0

    def test_randomness_high_for_gibberish(self):
        df = pd.DataFrame({
            "email_address": ["xk9mz7n@tempmail.invalid", "john.smith@gmail.invalid"],
            "domain": ["tempmail.invalid", "gmail.invalid"],
        })
        result = engineer_email_quality_features(df)
        assert result["email_randomness_score"].iloc[0] > result["email_randomness_score"].iloc[1]


# --- Behavioral features ---

class TestBehavioralFeatures:
    def test_adds_correct_columns(self, raw_df):
        result = engineer_behavioral_features(raw_df)
        expected = [
            "user_total_events", "user_total_campaigns", "user_engagement_rate",
            "user_avg_time_to_click", "user_median_time_to_click",
            "user_std_time_to_click", "user_device_diversity",
            "user_device_consistency", "user_hour_diversity",
            "user_weekend_ratio", "user_business_hours_ratio",
        ]
        for col in expected:
            assert col in result.columns, f"Missing: {col}"

    def test_single_event_user_no_nan(self, raw_df):
        """Users with 1 event should have std=0, not NaN."""
        result = engineer_behavioral_features(raw_df)
        assert result["user_std_time_to_click"].isna().sum() == 0

    def test_device_consistency_range(self, raw_df):
        result = engineer_behavioral_features(raw_df)
        assert result["user_device_consistency"].between(0, 1).all()


# --- Campaign features ---

class TestCampaignFeatures:
    def test_adds_correct_columns(self, raw_df):
        result = engineer_campaign_features(raw_df)
        expected = [
            "campaign_sequence_number", "campaign_week_number",
            "campaign_day_of_week", "days_since_last_campaign",
            "is_first_campaign_for_user", "campaign_engagement_rate",
            "user_rank_in_campaign",
        ]
        for col in expected:
            assert col in result.columns, f"Missing: {col}"

    def test_rank_between_0_and_1(self, raw_df):
        result = engineer_campaign_features(raw_df)
        assert result["user_rank_in_campaign"].between(0, 1).all()


# --- Full pipeline ---

class TestFeaturePipeline:
    def test_produces_correct_shape(self, raw_df):
        engine = TrueClickFeatureEngine()
        X, y, _ = engine.fit_transform(raw_df)
        expected_features = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
        assert X.shape[1] == expected_features
        assert X.shape[0] == len(raw_df)
        assert len(y) == len(raw_df)

    def test_no_nans_in_output(self, raw_df):
        engine = TrueClickFeatureEngine()
        X, y, _ = engine.fit_transform(raw_df)
        assert not np.isnan(X).any(), f"NaN count: {np.isnan(X).sum()}"

    def test_feature_names_match_columns(self, raw_df):
        engine = TrueClickFeatureEngine()
        X, _, _ = engine.fit_transform(raw_df)
        names = engine.get_feature_names()
        assert len(names) == X.shape[1]

    def test_y_is_binary(self, raw_df):
        engine = TrueClickFeatureEngine()
        _, y, _ = engine.fit_transform(raw_df)
        assert set(np.unique(y)).issubset({0, 1})

    def test_transform_after_fit(self, raw_df):
        engine = TrueClickFeatureEngine()
        X_fit, _, _ = engine.fit_transform(raw_df)
        X_trans, _ = engine.transform(raw_df)
        assert X_fit.shape == X_trans.shape
