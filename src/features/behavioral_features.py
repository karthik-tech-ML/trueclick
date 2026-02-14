"""
Per-user behavioral aggregates. Real users have consistent patterns --
same device, similar click times, clustered active hours. Bots are
either perfectly uniform (scanners) or chaotic (click farms).

All features are computed via groupby on email_address, then merged
back to the event-level DataFrame.
"""
import numpy as np
import pandas as pd


def engineer_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 18 per-user behavioral features.

    Users with only 1 event get NaN for std-based features,
    which the pipeline fills with 0 (no variance = no info).

    Expects: email_address, time_to_event_ms, campaign_id, device_type,
             hour_of_day, is_weekend, is_business_hours, event_timestamp
    """
    df = df.copy()

    # Pre-compute seconds for aggregation
    if "time_to_click_seconds" not in df.columns:
        df["time_to_click_seconds"] = df["time_to_event_ms"] / 1000.0

    # --- Group by user ---
    user_groups = df.groupby("email_address")

    # Event counts
    user_stats = user_groups.agg(
        user_total_events=("event_id", "count"),
        user_total_campaigns=("campaign_id", "nunique"),
        user_avg_time_to_click=("time_to_click_seconds", "mean"),
        user_median_time_to_click=("time_to_click_seconds", "median"),
        user_std_time_to_click=("time_to_click_seconds", "std"),
        user_min_time_to_click=("time_to_click_seconds", "min"),
        user_max_time_to_click=("time_to_click_seconds", "max"),
        user_device_diversity=("device_type", "nunique"),
        user_hour_diversity=("hour_of_day", "std"),
        user_weekend_ratio=("is_weekend", "mean"),
        user_business_hours_ratio=("is_business_hours", "mean"),
    ).reset_index()

    # Engagement rate: events / campaigns participated in
    user_stats["user_engagement_rate"] = (
        user_stats["user_total_events"] / user_stats["user_total_campaigns"]
    )

    # Night hours ratio (needs is_night_hours or manual calc)
    night = df.copy()
    night["_is_night"] = ((night["hour_of_day"] < 6) | (night["hour_of_day"] > 22)).astype(int)
    night_ratio = night.groupby("email_address")["_is_night"].mean().reset_index()
    night_ratio.columns = ["email_address", "user_night_hours_ratio"]
    user_stats = user_stats.merge(night_ratio, on="email_address", how="left")

    # Device consistency: fraction of events on most common device
    device_mode = (
        df.groupby("email_address")["device_type"]
        .agg(lambda x: x.value_counts().iloc[0] / len(x))
        .reset_index()
    )
    device_mode.columns = ["email_address", "user_device_consistency"]
    user_stats = user_stats.merge(device_mode, on="email_address", how="left")

    # Days active: count unique dates
    dates = df.copy()
    dates["_date"] = dates["event_timestamp"].dt.date
    days_active = dates.groupby("email_address")["_date"].nunique().reset_index()
    days_active.columns = ["email_address", "user_days_active"]
    user_stats = user_stats.merge(days_active, on="email_address", how="left")

    # Avg events per active day
    user_stats["user_avg_events_per_day"] = (
        user_stats["user_total_events"] / user_stats["user_days_active"]
    )

    # Temporal consistency: std of days between events (sorted by time)
    def _temporal_consistency(group):
        if len(group) < 2:
            return np.nan
        sorted_ts = group["event_timestamp"].sort_values()
        gaps = sorted_ts.diff().dt.total_seconds() / 86400  # days
        return gaps.std()

    temp_consistency = (
        df.groupby("email_address")
        .apply(_temporal_consistency, include_groups=False)
        .reset_index()
    )
    temp_consistency.columns = ["email_address", "user_temporal_consistency"]
    user_stats = user_stats.merge(temp_consistency, on="email_address", how="left")

    # --- Merge back to event level ---
    # Drop any columns that would collide
    merge_cols = [c for c in user_stats.columns if c.startswith("user_") or c == "email_address"]
    df = df.merge(user_stats[merge_cols], on="email_address", how="left")

    # Fill NaN for single-event users (std, temporal_consistency)
    fill_zero = [
        "user_std_time_to_click",
        "user_hour_diversity",
        "user_temporal_consistency",
    ]
    for col in fill_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df
