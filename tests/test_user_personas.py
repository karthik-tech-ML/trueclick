"""
Tests for user persona behavioral models.

Sub-population approach: some personas have user-level traits
(decided at creation) that create realistic overlap in aggregate
statistics. Tests verify distribution shapes and sub-population
proportions rather than hard bounds.
"""
from datetime import datetime

import numpy as np
import pytest

from src.user_personas import (
    CasualHuman,
    ClickFarmWorker,
    DisposableEmailUser,
    EngagedHuman,
    HoneypotAddress,
    SecurityScannerBot,
    MODERN_DESKTOP_UAS,
    MODERN_MOBILE_UAS,
    BOT_UAS,
    CLICK_FARM_UAS,
    CLICK_FARM_TABLET_UAS,
)


SEND_TIME = datetime(2024, 3, 15, 10, 0, 0)  # Friday 10am


def make_persona(cls, seed=42):
    rng = np.random.default_rng(seed)
    return cls(email="test@example.com", rng=rng)


# --- Timing constraints ---

class TestEngagedHumanTiming:
    def test_click_within_bounds(self):
        """5 seconds (fast clickers) to 48 hours"""
        min_ms = 5 * 1000
        max_ms = 48 * 60 * 60 * 1000

        for seed in range(100):
            p = make_persona(EngagedHuman, seed=seed)
            ms = p.time_to_click_ms(SEND_TIME)
            assert ms is not None
            assert min_ms <= ms <= max_ms, f"seed={seed}, ms={ms}"

    def test_fast_clicker_subpopulation(self):
        """~25% should be fast clickers (user-level trait)"""
        fast_count = 0
        n = 1000
        for seed in range(n):
            p = make_persona(EngagedHuman, seed=seed)
            if p._fast_clicker:
                fast_count += 1
        pct = fast_count / n
        assert 0.18 <= pct <= 0.32, f"fast_clicker_pct={pct:.2f}, expected ~0.25"

    def test_fast_clickers_consistently_fast(self):
        """Fast clickers should produce all events <10 min"""
        for seed in range(200):
            p = make_persona(EngagedHuman, seed=seed)
            if p._fast_clicker:
                for _ in range(10):
                    ms = p.time_to_click_ms(SEND_TIME)
                    assert ms <= 10 * 60 * 1000, f"fast clicker too slow: {ms}ms"

    def test_engagement_rate_roughly_35_pct(self):
        p = make_persona(EngagedHuman, seed=0)
        engaged = sum(1 for _ in range(1000) if p.should_engage())
        assert 270 <= engaged <= 430, f"engaged={engaged}/1000"


class TestCasualHumanTiming:
    def test_standard_click_within_bounds(self):
        """Standard users: 1 hour to 7 days"""
        for seed in range(100):
            p = make_persona(CasualHuman, seed=seed)
            if not p._batch_checker:
                ms = p.time_to_click_ms(SEND_TIME)
                assert ms is not None
                assert ms >= 60 * 60 * 1000, f"seed={seed}, ms={ms}"

    def test_batch_checker_subpopulation(self):
        """~20% batch checkers"""
        batch_count = 0
        n = 1000
        for seed in range(n):
            p = make_persona(CasualHuman, seed=seed)
            if p._batch_checker:
                batch_count += 1
        pct = batch_count / n
        assert 0.13 <= pct <= 0.28, f"batch_checker_pct={pct:.2f}"

    def test_batch_checkers_fast(self):
        """Batch checkers: 1-30 min"""
        for seed in range(200):
            p = make_persona(CasualHuman, seed=seed)
            if p._batch_checker:
                ms = p.time_to_click_ms(SEND_TIME)
                assert 60 * 1000 <= ms <= 30 * 60 * 1000


class TestSecurityScannerBotTiming:
    def test_instant_scanner_timing(self):
        """Non-gateway scanners: 100ms-5s"""
        for seed in range(200):
            p = make_persona(SecurityScannerBot, seed=seed)
            if not p._is_gateway:
                ms = p.time_to_click_ms(SEND_TIME)
                assert 100 <= ms <= 5000

    def test_privacy_gateway_timing(self):
        """Privacy gateways: 5 min - 48 hours (overlaps with humans)"""
        for seed in range(300):
            p = make_persona(SecurityScannerBot, seed=seed)
            if p._is_gateway:
                ms = p.time_to_click_ms(SEND_TIME)
                assert 5 * 60 * 1000 <= ms <= 48 * 60 * 60 * 1000

    def test_gateway_proportion(self):
        """~65% privacy gateways"""
        gw_count = 0
        n = 1000
        for seed in range(n):
            p = make_persona(SecurityScannerBot, seed=seed)
            if p._is_gateway:
                gw_count += 1
        pct = gw_count / n
        assert 0.55 <= pct <= 0.75, f"gateway_pct={pct:.2f}"

    def test_engagement_rate(self):
        """Gateways ~35%, instant ~30%"""
        p = make_persona(SecurityScannerBot, seed=0)
        engaged = sum(1 for _ in range(1000) if p.should_engage())
        assert 200 <= engaged <= 500, f"engaged={engaged}/1000"


class TestClickFarmWorkerTiming:
    def test_basic_worker_timing(self):
        """Basic workers: 5s to 10 min"""
        for seed in range(200):
            p = make_persona(ClickFarmWorker, seed=seed)
            if not p._sophisticated:
                ms = p.time_to_click_ms(SEND_TIME)
                assert 5000 <= ms <= 10 * 60 * 1000, f"seed={seed}, ms={ms}"

    def test_sophisticated_worker_timing(self):
        """Sophisticated workers: 5 min - 7 days (overlaps with humans)"""
        for seed in range(300):
            p = make_persona(ClickFarmWorker, seed=seed)
            if p._sophisticated:
                ms = p.time_to_click_ms(SEND_TIME)
                assert 5 * 60 * 1000 <= ms <= 7 * 24 * 60 * 60 * 1000

    def test_sophisticated_proportion(self):
        """~65% sophisticated workers"""
        soph_count = 0
        n = 1000
        for seed in range(n):
            p = make_persona(ClickFarmWorker, seed=seed)
            if p._sophisticated:
                soph_count += 1
        pct = soph_count / n
        assert 0.55 <= pct <= 0.75, f"sophisticated_pct={pct:.2f}"

    def test_sophisticated_uses_modern_ua(self):
        """Sophisticated workers always use modern UAs"""
        all_modern = set(MODERN_DESKTOP_UAS + MODERN_MOBILE_UAS)
        for seed in range(200):
            p = make_persona(ClickFarmWorker, seed=seed)
            if p._sophisticated:
                device = p.pick_device()
                ua = p.pick_user_agent(device)
                assert ua in all_modern, f"sophisticated worker got non-modern UA"


class TestDisposableEmailUserTiming:
    def test_timing_overlaps_with_humans(self):
        """10 min - 7 days (CasualHuman-like)"""
        min_ms = 10 * 60 * 1000
        max_ms = 7 * 24 * 60 * 60 * 1000

        for seed in range(100):
            p = make_persona(DisposableEmailUser, seed=seed)
            ms = p.time_to_click_ms(SEND_TIME)
            assert ms is not None
            assert min_ms <= ms <= max_ms, f"seed={seed}, ms={ms}"

    def test_very_low_engagement(self):
        p = make_persona(DisposableEmailUser, seed=0)
        engaged = sum(1 for _ in range(1000) if p.should_engage())
        assert engaged <= 100, f"engaged={engaged}/1000, expected ~50"


class TestHoneypotAddress:
    def test_never_engages(self):
        p = make_persona(HoneypotAddress)
        for _ in range(100):
            assert p.should_engage() is False

    def test_generate_engagement_returns_none(self):
        p = make_persona(HoneypotAddress)
        for _ in range(100):
            assert p.generate_engagement(SEND_TIME) is None


# --- Device distribution ---

class TestDeviceDistribution:
    def test_engaged_human_prefers_mobile(self):
        mobile_count = 0
        n = 500
        for seed in range(n):
            p = make_persona(EngagedHuman, seed=seed)
            if p._preferred_device == "mobile":
                mobile_count += 1
        pct = mobile_count / n
        assert 0.55 <= pct <= 0.75, f"mobile pct={pct:.2f}"

    def test_click_farm_basic_mostly_mobile(self):
        """Basic workers: mobile/tablet"""
        for seed in range(200):
            p = make_persona(ClickFarmWorker, seed=seed)
            if not p._sophisticated:
                devices = [p.pick_device() for _ in range(50)]
                assert all(d in ("mobile", "tablet") for d in devices)

    def test_click_farm_sophisticated_uses_desktop(self):
        """Sophisticated workers: mobile/desktop (like humans)"""
        desktop_seen = False
        for seed in range(200):
            p = make_persona(ClickFarmWorker, seed=seed)
            if p._sophisticated:
                for _ in range(20):
                    if p.pick_device() == "desktop":
                        desktop_seen = True
                        break
            if desktop_seen:
                break
        assert desktop_seen, "sophisticated workers should sometimes use desktop"

    def test_scanner_bot_instant_mostly_unknown(self):
        """Non-gateway scanners: mostly unknown device"""
        for seed in range(500):
            p = make_persona(SecurityScannerBot, seed=seed)
            if not p._is_gateway:
                devices = [p.pick_device() for _ in range(100)]
                unknown_pct = devices.count("unknown") / len(devices)
                assert unknown_pct >= 0.50
                break

    def test_scanner_bot_gateway_varies_devices(self):
        """Privacy gateways have device preference (desktop/mobile)"""
        desktop_seen = False
        mobile_seen = False
        for seed in range(200):
            p = make_persona(SecurityScannerBot, seed=seed)
            if p._is_gateway:
                for _ in range(20):
                    d = p.pick_device()
                    if d == "desktop":
                        desktop_seen = True
                    elif d == "mobile":
                        mobile_seen = True
            if desktop_seen and mobile_seen:
                break
        assert desktop_seen and mobile_seen


# --- User agent strings ---

class TestUserAgents:
    def test_engaged_human_mostly_modern_uas(self):
        all_modern = set(MODERN_DESKTOP_UAS + MODERN_MOBILE_UAS)
        valid_old = set(CLICK_FARM_UAS + CLICK_FARM_TABLET_UAS)
        modern_count = 0
        n = 200
        for _ in range(n):
            p = make_persona(EngagedHuman, seed=np.random.randint(0, 10000))
            device = p.pick_device()
            ua = p.pick_user_agent(device)
            if ua in all_modern:
                modern_count += 1
            else:
                assert ua in valid_old, f"unexpected UA: {ua}"
        modern_pct = modern_count / n
        assert modern_pct >= 0.90, f"modern_pct={modern_pct:.2f}"

    def test_scanner_bot_instant_uses_mixed_uas(self):
        """Non-gateway scanners use mix of bot and modern UAs"""
        all_uas = set(BOT_UAS + MODERN_DESKTOP_UAS + MODERN_MOBILE_UAS)
        for seed in range(500):
            p = make_persona(SecurityScannerBot, seed=seed)
            if not p._is_gateway:
                for _ in range(20):
                    ua = p.pick_user_agent("desktop")
                    assert ua in all_uas
                break

    def test_scanner_bot_gateway_uses_modern_uas(self):
        """Privacy gateways use modern UAs"""
        all_modern = set(MODERN_DESKTOP_UAS + MODERN_MOBILE_UAS)
        for seed in range(200):
            p = make_persona(SecurityScannerBot, seed=seed)
            if p._is_gateway:
                for _ in range(20):
                    ua = p.pick_user_agent("desktop")
                    assert ua in all_modern
                break

    def test_click_farm_basic_ua_distribution(self):
        """Basic workers: mostly outdated UAs"""
        valid_farm = set(CLICK_FARM_UAS + CLICK_FARM_TABLET_UAS)
        all_modern = set(MODERN_DESKTOP_UAS + MODERN_MOBILE_UAS)
        outdated_count = 0
        n = 0
        for seed in range(500):
            p = make_persona(ClickFarmWorker, seed=seed)
            if not p._sophisticated:
                device = p.pick_device()
                ua = p.pick_user_agent(device)
                if ua in valid_farm:
                    outdated_count += 1
                else:
                    assert ua in all_modern
                n += 1
        if n > 0:
            outdated_pct = outdated_count / n
            assert outdated_pct >= 0.75, f"outdated_pct={outdated_pct:.2f}"

    def test_honeypot_returns_empty_ua(self):
        p = make_persona(HoneypotAddress)
        assert p.pick_user_agent("unknown") == ""


# --- Labels ---

class TestTrafficLabels:
    @pytest.mark.parametrize("cls,expected_type,expected_valid", [
        (EngagedHuman, "legitimate", True),
        (CasualHuman, "legitimate", True),
        (SecurityScannerBot, "scanner_bot", False),
        (ClickFarmWorker, "click_farm", False),
        (DisposableEmailUser, "disposable", False),
        (HoneypotAddress, "honeypot", False),
    ])
    def test_traffic_type_and_validity(self, cls, expected_type, expected_valid):
        p = make_persona(cls)
        assert p.traffic_type == expected_type
        assert p.is_valid == expected_valid


# --- Engagement event structure ---

class TestEngagementEvent:
    def test_engaged_human_event_has_required_keys(self):
        p = make_persona(EngagedHuman, seed=1)
        event = None
        for seed in range(100):
            p = make_persona(EngagedHuman, seed=seed)
            event = p.generate_engagement(SEND_TIME)
            if event is not None:
                break
        assert event is not None, "No engagement in 100 tries"
        assert set(event.keys()) == {"time_to_event_ms", "device_type", "user_agent", "email_client"}
        assert isinstance(event["time_to_event_ms"], int)
        assert event["device_type"] in ("mobile", "desktop", "tablet", "unknown")
        assert len(event["user_agent"]) > 0
