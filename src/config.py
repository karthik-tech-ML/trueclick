"""
Project-wide constants. Change N_USERS/N_CAMPAIGNS here,
everything downstream picks it up.
"""
from pathlib import Path

# --- Dataset size ---
N_USERS = 10_000
N_CAMPAIGNS = 20
INVALID_RATIO = 0.25

# --- Time range for campaigns ---
START_DATE = "2024-01-01"
END_DATE = "2024-05-31"

# --- Paths ---
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
EDA_PLOTS_DIR = OUTPUT_DIR / "eda_plots"

# --- Persona mix (must sum to 1.0) ---
PERSONA_DISTRIBUTION = {
    "engaged_human": 0.375,
    "casual_human": 0.375,
    "scanner_bot": 0.10,
    "click_farm": 0.075,
    "disposable": 0.05,
    "honeypot": 0.025,
}

# Sanity check at import time
assert abs(sum(PERSONA_DISTRIBUTION.values()) - 1.0) < 1e-9, "Persona weights don't sum to 1.0"

# --- Disposable email domains ---
# Using .invalid TLD (IANA-reserved, can never resolve) so generated
# emails are safe to push to GitHub without risking real inboxes.
DISPOSABLE_DOMAINS = [
    "tempmail.invalid",
    "10minutemail.invalid",
    "guerrillamail.invalid",
    "mailinator.invalid",
    "throwaway.invalid",
    "yopmail.invalid",
    "sharklasers.invalid",
    "guerrillamailblock.invalid",
    "grr.invalid",
    "dispostable.invalid",
]

# --- Legitimate email domains (weighted by market share) ---
# .invalid TLD guarantees these can never be real addresses.
LEGIT_DOMAINS = {
    "gmail.invalid": 0.45,
    "yahoo.invalid": 0.15,
    "outlook.invalid": 0.12,
    "hotmail.invalid": 0.08,
    "icloud.invalid": 0.06,
    "aol.invalid": 0.04,
    "protonmail.invalid": 0.03,
    "comcast.invalid": 0.03,
    "live.invalid": 0.02,
    "mail.invalid": 0.02,
}

# --- Honeypot prefixes ---
HONEYPOT_PREFIXES = [
    "noreply",
    "abuse",
    "postmaster",
    "spam-trap",
    "no-reply",
    "mailer-daemon",
    "devnull",
    "blackhole",
]

# --- Click velocity buckets ---
VELOCITY_THRESHOLDS = {
    "instant": 5_000,       # < 5 seconds
    "fast": 60_000,         # 5s - 60s
    "normal": 3_600_000,    # 1min - 60min
    # anything above = "slow"
}

RANDOM_SEED = 42
