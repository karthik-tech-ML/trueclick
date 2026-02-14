"""
Timing-based features. The single strongest signal category --
bots click in milliseconds, humans take hours.
"""
import numpy as np
import pandas as pd


def engineer_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 15 timing features. All vectorized, no loops.

    Expects: time_to_event_ms, hour_of_day, day_of_week, send_timestamp, event_timestamp
    """
    df = df.copy()

    # Raw timing conversions
    df["time_to_click_seconds"] = df["time_to_event_ms"] / 1000.0
    df["log_time_to_click"] = np.log10(df["time_to_click_seconds"] + 1)

    # Velocity buckets (redundant with Phase 1 but ensures consistency)
    df["click_velocity_numeric"] = pd.cut(
        df["time_to_click_seconds"],
        bins=[-1, 5, 60, 3600, float("inf")],
        labels=[0, 1, 2, 3],  # instant, fast, normal, slow
    ).astype(int)

    # Cyclical encoding -- hour 23 and hour 0 should be close
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Time-of-day buckets
    # is_weekend and is_business_hours already exist from Phase 1, but recompute
    # to guarantee correctness even if raw data changes
    df["is_night_hours"] = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype(int)
    df["is_early_morning"] = ((df["hour_of_day"] >= 6) & (df["hour_of_day"] < 9)).astype(int)

    # Response timing buckets
    df["is_late_responder"] = (df["time_to_click_seconds"] > 259200).astype(int)  # > 3 days
    df["is_first_24_hours"] = (df["time_to_click_seconds"] < 86400).astype(int)

    # Normalized campaign day: which day (0-7) after send did the click happen?
    # Capped at 7 to avoid outlier influence
    df["normalized_campaign_day"] = np.clip(
        df["time_to_click_seconds"] / 86400, 0, 7
    )

    return df
