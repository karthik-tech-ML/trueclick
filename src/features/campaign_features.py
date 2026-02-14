"""
Campaign-level context features. Where this campaign sits in the
sequence, how popular it is, how early/late the user clicked
relative to everyone else.
"""
import numpy as np
import pandas as pd


def engineer_campaign_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 7 campaign context features.

    Expects: campaign_id, send_timestamp, event_timestamp, email_address,
             time_to_event_ms
    """
    df = df.copy()

    # --- Campaign metadata ---
    campaign_meta = (
        df.groupby("campaign_id")["send_timestamp"]
        .first()
        .sort_values()
        .reset_index()
    )
    campaign_meta["campaign_sequence_number"] = range(1, len(campaign_meta) + 1)
    campaign_meta["campaign_week_number"] = campaign_meta["send_timestamp"].dt.isocalendar().week.astype(int)
    campaign_meta["campaign_day_of_week"] = campaign_meta["send_timestamp"].dt.weekday

    # Days since last campaign
    campaign_meta["days_since_last_campaign"] = (
        campaign_meta["send_timestamp"].diff().dt.total_seconds() / 86400
    ).fillna(0)

    # Drop send_timestamp to avoid merge collision
    campaign_merge = campaign_meta.drop(columns=["send_timestamp"])
    df = df.merge(campaign_merge, on="campaign_id", how="left")

    # --- Per-campaign engagement rate ---
    # What fraction of all users clicked this campaign?
    total_users = df["email_address"].nunique()
    campaign_engagement = (
        df.groupby("campaign_id")["email_address"]
        .nunique()
        .reset_index()
    )
    campaign_engagement.columns = ["campaign_id", "_clickers"]
    campaign_engagement["campaign_engagement_rate"] = (
        campaign_engagement["_clickers"] / total_users
    )
    df = df.merge(
        campaign_engagement[["campaign_id", "campaign_engagement_rate"]],
        on="campaign_id",
        how="left",
    )

    # --- Is this the user's first campaign? ---
    user_first = (
        df.groupby("email_address")["send_timestamp"]
        .min()
        .reset_index()
    )
    user_first.columns = ["email_address", "_first_send"]
    df = df.merge(user_first, on="email_address", how="left")
    df["is_first_campaign_for_user"] = (
        df["send_timestamp"] == df["_first_send"]
    ).astype(int)
    df = df.drop(columns=["_first_send"])

    # --- User rank in campaign: percentile of click time ---
    # 0 = fastest clicker, 1 = slowest. Bots cluster near 0.
    df["user_rank_in_campaign"] = df.groupby("campaign_id")[
        "time_to_event_ms"
    ].rank(pct=True)

    return df
