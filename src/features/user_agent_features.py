"""
User agent string features. Bots use old IE, crawl signatures,
or suspiciously short UA strings. Humans use modern Chrome/Safari.
"""
import re

import numpy as np
import pandas as pd


# --- Browser detection patterns (order matters: first match wins) ---
BROWSER_PATTERNS = [
    ("Chrome", re.compile(r"Chrome/[\d.]+")),
    ("Safari", re.compile(r"Safari/[\d.]+(?!.*Chrome)")),
    ("Firefox", re.compile(r"Firefox/[\d.]+")),
    ("Edge", re.compile(r"Edg/[\d.]+")),
    ("IE", re.compile(r"(?:MSIE|Trident)")),
]

OS_PATTERNS = [
    ("iOS", re.compile(r"iPhone|iPad")),
    ("Android", re.compile(r"Android")),
    ("macOS", re.compile(r"Macintosh")),
    ("Windows", re.compile(r"Windows")),
    ("Linux", re.compile(r"Linux")),
]

BOT_KEYWORDS = ["bot", "crawler", "spider", "slurp", "msnbot", "baiduspider"]
SUSPICIOUS_TOKENS = ["compatible", "MSIE", "Windows NT 6.1"]


def _extract_browser(ua: str) -> str:
    for name, pattern in BROWSER_PATTERNS:
        if pattern.search(ua):
            return name
    return "Unknown"


def _extract_os(ua: str) -> str:
    for name, pattern in OS_PATTERNS:
        if pattern.search(ua):
            return name
    return "Unknown"


def engineer_user_agent_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts 10 features from user agent strings.

    Handles empty/missing UAs by treating them as 'Unknown' across the board.
    """
    df = df.copy()
    ua = df["user_agent"].fillna("")

    df["ua_length"] = ua.str.len()
    df["is_mobile_ua"] = ua.str.contains("Mobile|Android|iPhone", regex=True).astype(int)
    df["is_desktop_ua"] = ua.str.contains("Windows|Macintosh", regex=True).astype(int)

    # Bot detection: case-insensitive search for bot keywords
    ua_lower = ua.str.lower()
    df["is_bot_ua"] = ua_lower.apply(
        lambda x: int(any(kw in x for kw in BOT_KEYWORDS))
    )

    # Browser and OS family
    df["browser_family"] = ua.apply(_extract_browser)
    df["os_family"] = ua.apply(_extract_os)

    # Old browser flag (IE 9/10, Trident 5)
    df["has_old_browser"] = ua.str.contains(r"MSIE|Trident/5", regex=True).astype(int)

    # String complexity signals
    df["ua_word_count"] = ua.str.split().str.len().fillna(0).astype(int)

    # Version number present? (e.g., Chrome/120.0.0.0)
    df["ua_has_version"] = ua.str.contains(r"\d+\.\d+", regex=True).astype(int)

    # Count of suspicious tokens
    df["ua_suspicious_keywords"] = ua.apply(
        lambda x: sum(1 for token in SUSPICIOUS_TOKENS if token in x)
    )

    return df
