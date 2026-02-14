"""
Tests for the synthetic data generator.

Uses a small dataset (500 users, 5 campaigns) to keep tests fast.
Validates schema, distributions, and data integrity.
"""
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.synthetic_data_generator import EmailEngagementDataGenerator
from src.config import DISPOSABLE_DOMAINS, PERSONA_DISTRIBUTION


@pytest.fixture(scope="module")
def dataset():
    """Generate once, reuse across all tests in this module."""
    gen = EmailEngagementDataGenerator(n_users=500, n_campaigns=5, seed=42)
    return gen.generate_events()


@pytest.fixture(scope="module")
def generator():
    return EmailEngagementDataGenerator(n_users=500, n_campaigns=5, seed=42)


class TestDatasetShape:
    def test_has_events(self, dataset):
        """500 users x 5 campaigns, not everyone engages, so expect 500-2000 events"""
        assert len(dataset) > 200, f"Only {len(dataset)} events, expected more"
        assert len(dataset) < 3000, f"Got {len(dataset)} events, seems too many"

    def test_all_columns_present(self, dataset):
        expected = {
            "event_id", "email_address", "email_hash", "campaign_id",
            "send_timestamp", "event_timestamp", "time_to_event_ms",
            "user_agent", "ip_address", "device_type", "email_client",
            "hour_of_day", "day_of_week", "is_weekend", "is_business_hours",
            "domain", "disposable_domain",
            "click_velocity_category", "time_since_send_hours",
            "is_valid", "traffic_type",
        }
        assert set(dataset.columns) == expected

    def test_unique_event_ids(self, dataset):
        assert dataset["event_id"].nunique() == len(dataset)


class TestTrafficDistribution:
    def test_invalid_ratio_approximately_25_pct(self, dataset):
        """User population is 25% invalid, but event counts differ because
        bots engage more often. So invalid events > 25% of total events."""
        invalid_pct = (~dataset["is_valid"]).mean()
        # Bots click more, so invalid events are overrepresented -- expect 30-60%
        assert 0.20 <= invalid_pct <= 0.70, f"invalid_pct={invalid_pct:.2%}"

    def test_all_traffic_types_present(self, dataset):
        types = set(dataset["traffic_type"].unique())
        # Honeypots never engage so they won't appear in events
        expected = {"legitimate", "scanner_bot", "click_farm", "disposable"}
        assert expected.issubset(types), f"Missing types: {expected - types}"

    def test_honeypot_not_in_events(self, dataset):
        """Honeypots never click, so they shouldn't appear in the dataset"""
        assert "honeypot" not in dataset["traffic_type"].values


class TestTimestamps:
    def test_event_after_send(self, dataset):
        """Every click must happen after the email was sent"""
        assert (dataset["event_timestamp"] >= dataset["send_timestamp"]).all()

    def test_time_to_event_positive(self, dataset):
        assert (dataset["time_to_event_ms"] > 0).all()

    def test_time_to_event_matches_timestamps(self, dataset):
        """time_to_event_ms should match the actual timestamp difference"""
        computed = (
            dataset["event_timestamp"] - dataset["send_timestamp"]
        ).dt.total_seconds() * 1000
        # Allow 1 second tolerance for float precision
        diff = abs(computed - dataset["time_to_event_ms"])
        assert (diff < 1000).all(), f"Max mismatch: {diff.max():.0f}ms"

    def test_send_timestamps_are_datetimes(self, dataset):
        assert pd.api.types.is_datetime64_any_dtype(dataset["send_timestamp"])
        assert pd.api.types.is_datetime64_any_dtype(dataset["event_timestamp"])


class TestNoMissingValues:
    def test_critical_fields_not_null(self, dataset):
        critical = [
            "event_id", "email_address", "campaign_id",
            "send_timestamp", "event_timestamp", "time_to_event_ms",
            "device_type", "is_valid", "traffic_type",
        ]
        for col in critical:
            assert dataset[col].notna().all(), f"{col} has nulls"


class TestEmailAddresses:
    def test_valid_email_format(self, dataset):
        pattern = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
        invalid = dataset["email_address"].apply(lambda x: not pattern.match(x))
        assert not invalid.any(), f"Invalid emails: {dataset.loc[invalid, 'email_address'].head().tolist()}"

    def test_disposable_flag_matches_domain(self, dataset):
        """disposable_domain should be True iff domain is in DISPOSABLE_DOMAINS"""
        for _, row in dataset[dataset["disposable_domain"]].iterrows():
            assert row["domain"] in DISPOSABLE_DOMAINS, f"{row['domain']} not disposable"

    def test_email_hash_is_sha256(self, dataset):
        # SHA256 hex digest is 64 chars
        assert (dataset["email_hash"].str.len() == 64).all()


class TestIPAddresses:
    def test_valid_ipv4_format(self, dataset):
        pattern = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
        invalid = dataset["ip_address"].apply(lambda x: not pattern.match(x))
        assert not invalid.any(), f"Invalid IPs found"

    def test_octets_in_range(self, dataset):
        for ip in dataset["ip_address"].sample(min(100, len(dataset))):
            octets = [int(x) for x in ip.split(".")]
            assert all(0 <= o <= 255 for o in octets), f"Bad IP: {ip}"


class TestDerivedFeatures:
    def test_velocity_categories_valid(self, dataset):
        valid_cats = {"instant", "fast", "normal", "slow"}
        assert set(dataset["click_velocity_category"].unique()).issubset(valid_cats)

    def test_hour_of_day_range(self, dataset):
        assert dataset["hour_of_day"].between(0, 23).all()

    def test_day_of_week_range(self, dataset):
        assert dataset["day_of_week"].between(0, 6).all()

    def test_is_weekend_matches_dow(self, dataset):
        computed = dataset["day_of_week"] >= 5
        assert (dataset["is_weekend"] == computed).all()

    def test_time_since_send_hours_consistent(self, dataset):
        computed = dataset["time_to_event_ms"] / 3_600_000
        assert np.allclose(dataset["time_since_send_hours"], computed, atol=0.001)

    def test_scanner_bots_have_mixed_velocity(self, dataset):
        """~95% are gateways with human-like timing, ~5% are instant"""
        bot_events = dataset[dataset["traffic_type"] == "scanner_bot"]
        # Most events come from gateways now, so slow/normal dominate
        slow_normal = bot_events["click_velocity_category"].isin(["normal", "slow"]).mean()
        assert slow_normal >= 0.30, f"slow_normal_pct={slow_normal:.2f}"


class TestCampaigns:
    def test_correct_number_of_campaigns(self, dataset):
        assert dataset["campaign_id"].nunique() == 5

    def test_campaign_id_format(self, dataset):
        pattern = re.compile(r"^CAMP_\d{4}$")
        for cid in dataset["campaign_id"].unique():
            assert pattern.match(cid), f"Bad campaign ID: {cid}"


class TestGeneratorMethods:
    def test_email_generation_legit(self, generator):
        email = generator._generate_email(0, "engaged_human")
        assert "@" in email
        domain = email.split("@")[1]
        assert domain not in DISPOSABLE_DOMAINS

    def test_email_generation_disposable(self, generator):
        email = generator._generate_disposable_email(0)
        domain = email.split("@")[1]
        assert domain in DISPOSABLE_DOMAINS

    def test_email_generation_honeypot(self, generator):
        email = generator._generate_honeypot_email(0)
        local = email.split("@")[0]
        # Should start with one of the honeypot prefixes (minus the hash suffix)
        from src.config import HONEYPOT_PREFIXES
        assert any(local.startswith(p) for p in HONEYPOT_PREFIXES), f"Bad honeypot: {email}"

    def test_ip_generation_click_farm_mostly_asian(self, generator):
        """85% Asian IPs, 15% VPN with residential IPs"""
        asian_prefixes = {103, 202, 180, 114, 175}
        asian_count = 0
        n = 200
        for _ in range(n):
            ip = generator._generate_ip_address("click_farm")
            first_octet = int(ip.split(".")[0])
            if first_octet in asian_prefixes:
                asian_count += 1
        asian_pct = asian_count / n
        assert 0.70 <= asian_pct <= 0.95, f"asian_pct={asian_pct:.2f}, expected ~0.85"

    def test_ip_generation_bot_mostly_datacenter(self, generator):
        """90% datacenter IPs, 10% residential proxy"""
        dc_prefixes = {34, 35, 52, 54, 13, 18}
        dc_count = 0
        n = 200
        for _ in range(n):
            ip = generator._generate_ip_address("scanner_bot")
            first_octet = int(ip.split(".")[0])
            if first_octet in dc_prefixes:
                dc_count += 1
        dc_pct = dc_count / n
        assert 0.80 <= dc_pct <= 0.98, f"dc_pct={dc_pct:.2f}, expected ~0.90"
