"""
Email address quality signals. Random strings like x7k9m2n@tempmail.com
look nothing like john.smith@gmail.com -- entropy and character patterns
capture that difference.
"""
import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.config import DISPOSABLE_DOMAINS, HONEYPOT_PREFIXES, LEGIT_DOMAINS

# Domains that look like free webmail (using .invalid versions)
FREE_DOMAINS = {
    "gmail.invalid", "yahoo.invalid", "outlook.invalid",
    "hotmail.invalid", "aol.invalid", "icloud.invalid",
    "protonmail.invalid", "live.invalid", "mail.invalid",
    "comcast.invalid",
}

CONSONANTS = set("bcdfghjklmnpqrstvwxyz")


def _shannon_entropy(s: str) -> float:
    """Bits per character. Random strings ≈ 3-4, 'aaaaaa' ≈ 0."""
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum(
        (c / length) * math.log2(c / length) for c in counts.values()
    )


def _randomness_score(s: str) -> float:
    """
    Ratio of consonant clusters to total length.
    'xkcd7mq' scores high, 'john.smith' scores low.
    """
    if not s:
        return 0.0
    s_lower = s.lower()
    consonant_count = sum(1 for c in s_lower if c in CONSONANTS)
    return consonant_count / len(s)


def engineer_email_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 12 email quality features.

    Expects: email_address, domain columns.
    """
    df = df.copy()

    # Domain classification
    df["domain_is_free"] = df["domain"].isin(FREE_DOMAINS).astype(int)
    df["domain_is_disposable"] = df["domain"].isin(set(DISPOSABLE_DOMAINS)).astype(int)
    df["domain_is_corporate"] = (
        (~df["domain"].isin(FREE_DOMAINS)) & (~df["domain"].isin(set(DISPOSABLE_DOMAINS)))
    ).astype(int)

    # Local part analysis (everything before @)
    local = df["email_address"].str.split("@").str[0]

    df["email_local_length"] = local.str.len()
    df["email_has_numbers"] = local.str.contains(r"\d", regex=True).astype(int)
    df["email_has_dots"] = local.str.contains(r"\.", regex=True).astype(int)
    df["email_has_underscore"] = local.str.contains("_").astype(int)

    # Shannon entropy of local part (high = random, low = structured)
    df["email_entropy"] = local.apply(_shannon_entropy)

    # Honeypot pattern: starts with noreply, abuse, postmaster, etc.
    honeypot_pattern = "|".join(f"^{p}" for p in HONEYPOT_PREFIXES)
    df["is_honeypot_pattern"] = local.str.contains(
        honeypot_pattern, regex=True, case=False
    ).astype(int)

    # Randomness score: high consonant density = probably auto-generated
    df["email_randomness_score"] = local.apply(_randomness_score)

    return df
