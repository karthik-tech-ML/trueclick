"""
Behavioral models for 6 email user types.

Each persona defines: how fast they click, what device they use,
what their user agent looks like, and how often they engage.

Timing distributions are the core signal -- but distributions
overlap realistically: some bots add human-like delays (privacy
gateways), some humans click fast (push notifications), and
sophisticated click farms mimic human timing. This forces the
model to use multiple feature categories, not just timing alone.
"""
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

# --- User agent pools ---
# Real-ish strings. Models don't care about exact versions,
# but the pattern matters (bot UAs vs modern browser UAs).

MODERN_DESKTOP_UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0",
]

MODERN_MOBILE_UAS = [
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_1_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.6099.43 Mobile Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/120.0.6099.50 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 14; SM-S918B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.6099.43 Mobile Safari/537.36",
]

BOT_UAS = [
    "Mozilla/5.0 (compatible; MSIE 9.0; Windows NT 6.1; Trident/5.0)",
    "Googlebot/2.1 (+http://www.google.com/bot.html)",
    "Mozilla/5.0 (compatible; Yahoo! Slurp; http://help.yahoo.com/help/us/ysearch/slurp)",
    "Mozilla/5.0 (compatible; Baiduspider/2.0; +http://www.baidu.com/search/spider.html)",
    "Mozilla/5.0 (compatible; MSIE 10.0; Windows NT 6.1; Trident/6.0)",
    "Mozilla/4.0 (compatible; MSIE 7.0; Windows NT 5.1)",
    "msnbot/2.0b (+http://search.msn.com/msnbot.htm)",
]

CLICK_FARM_UAS = [
    "Mozilla/5.0 (Linux; Android 9; Redmi Note 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Mobile Safari/537.36",
    "Mozilla/5.0 (Linux; Android 9; SM-J730G) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/89.0.4389.105 Mobile Safari/537.36",
    "Mozilla/5.0 (Linux; Android 8.1.0; vivo 1811) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/87.0.4280.141 Mobile Safari/537.36",
    "Mozilla/5.0 (Linux; Android 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/83.0.4103.106 Mobile Safari/537.36",
    "Mozilla/5.0 (Linux; Android 10; RMX1911) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.210 Mobile Safari/537.36",
]

CLICK_FARM_TABLET_UAS = [
    "Mozilla/5.0 (Linux; Android 9; SM-T515) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.120 Safari/537.36",
    "Mozilla/5.0 (Linux; Android 8.1.0; Lenovo TB-X304F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/87.0.4280.141 Safari/537.36",
]

EMAIL_CLIENTS = ["gmail_web", "outlook_app", "apple_mail", "yahoo_mail", "thunderbird"]
INVALID_EMAIL_CLIENTS = ["unknown", "gmail_web", "outlook_web"]


class UserPersona(ABC):
    """
    Base for all user types. Subclasses define behavioral distributions.

    rng is a numpy Generator -- pass one seeded per-user so results
    are reproducible but each user gets different random draws.
    """

    traffic_type: str = "legitimate"
    is_valid: bool = True

    def __init__(self, email: str, rng: np.random.Generator):
        self.email = email
        self.domain = email.split("@")[1]
        self.rng = rng
        # Preferred device gets picked once at creation, stays for life
        self._preferred_device: Optional[str] = None

    @abstractmethod
    def should_engage(self) -> bool:
        """Roll the dice: does this user click this campaign?"""
        ...

    @abstractmethod
    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        """
        Milliseconds from send to click. Returns None if no engagement.
        send_time used for circadian rhythm adjustments.
        """
        ...

    @abstractmethod
    def pick_device(self) -> str:
        """'mobile', 'desktop', 'tablet', or 'unknown'"""
        ...

    @abstractmethod
    def pick_user_agent(self, device: str) -> str:
        """UA string matching the device type."""
        ...

    def pick_email_client(self) -> str:
        return self.rng.choice(EMAIL_CLIENTS)

    def generate_engagement(self, send_time: datetime) -> Optional[dict]:
        """
        Full engagement event or None.
        Returns dict with timing, device, UA, email client.
        """
        if not self.should_engage():
            return None

        delay_ms = self.time_to_click_ms(send_time)
        if delay_ms is None:
            return None

        device = self.pick_device()
        return {
            "time_to_event_ms": int(delay_ms),
            "device_type": device,
            "user_agent": self.pick_user_agent(device),
            "email_client": self.pick_email_client(),
        }


class EngagedHuman(UserPersona):
    """
    Power users: open most campaigns, click within minutes to hours.
    65% mobile, sticks to preferred device 85% of the time.
    Mostly daytime (circadian rhythm) but 5% are night owls.

    Sub-populations (decided at user creation):
    - Standard (80%): lognormal, median ~245 min
    - Fast clickers (20%): push notification users who respond
      in 5s-5min. Their per-user min/median overlaps with basic
      click farm workers on all timing aggregates.
    """

    traffic_type = "legitimate"
    is_valid = True

    def __init__(self, email: str, rng: np.random.Generator):
        super().__init__(email, rng)
        self._preferred_device = "mobile" if rng.random() < 0.65 else "desktop"
        # Decided at user creation, consistent across all events
        self._fast_clicker = rng.random() < 0.25

    def should_engage(self) -> bool:
        return self.rng.random() < 0.35

    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        if self._fast_clicker:
            # Per-user trait: always fast. Median ~45s, min can go
            # as low as 5s (instant push notification tap).
            seconds = self.rng.lognormal(mean=3.8, sigma=0.9)
            seconds = np.clip(seconds, 5, 600)
            return int(seconds * 1000)

        # Normal: lognormal in minutes, median ~245 min, tail to 48h
        minutes = self.rng.lognormal(mean=5.5, sigma=1.2)
        minutes = np.clip(minutes, 10, 48 * 60)

        # Circadian filter: 95% respect it, 5% night owls pass through
        click_time = send_time + timedelta(minutes=minutes)
        hour = click_time.hour
        if (hour < 7 or hour >= 23) and self.rng.random() > 0.05:
            shift_hours = (8 - hour) % 24
            minutes += shift_hours * 60

        minutes = np.clip(minutes, 10, 48 * 60)
        return int(minutes * 60 * 1000)

    def pick_device(self) -> str:
        if self.rng.random() < 0.85:
            return self._preferred_device
        return "desktop" if self._preferred_device == "mobile" else "mobile"

    def pick_user_agent(self, device: str) -> str:
        # 3% on locked-down corporate machines or old phones
        if self.rng.random() < 0.03:
            return self.rng.choice(CLICK_FARM_UAS)
        if device == "mobile":
            return self.rng.choice(MODERN_MOBILE_UAS)
        return self.rng.choice(MODERN_DESKTOP_UAS)


class CasualHuman(UserPersona):
    """
    Occasional readers: low engagement, slower clicks, more mobile-heavy.
    Similar to EngagedHuman but lazier -- longer tail, lower rate.

    15% are "batch checkers" who accumulate emails and blast through
    them quickly. Their median timing (~2-10 min) overlaps with
    sophisticated click farm workers.
    """

    traffic_type = "legitimate"
    is_valid = True

    def __init__(self, email: str, rng: np.random.Generator):
        super().__init__(email, rng)
        self._preferred_device = "mobile" if rng.random() < 0.75 else "desktop"
        self._batch_checker = rng.random() < 0.20

    def should_engage(self) -> bool:
        return self.rng.random() < 0.15

    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        if self._batch_checker:
            # Opens email app, clicks through everything quickly
            minutes = self.rng.lognormal(mean=1.5, sigma=0.8)
            minutes = np.clip(minutes, 1, 30)
            return int(minutes * 60 * 1000)

        # Slower: mean=6.5, sigma=1.5 => median ~665 min, tail to 7 days
        minutes = self.rng.lognormal(mean=6.5, sigma=1.5)
        minutes = np.clip(minutes, 60, 7 * 24 * 60)

        # Circadian filter: 95% respect it, 5% night owls
        click_time = send_time + timedelta(minutes=minutes)
        hour = click_time.hour
        if (hour < 7 or hour >= 23) and self.rng.random() > 0.05:
            shift_hours = (8 - hour) % 24
            minutes += shift_hours * 60

        minutes = np.clip(minutes, 60, 7 * 24 * 60)
        return int(minutes * 60 * 1000)

    def pick_device(self) -> str:
        if self.rng.random() < 0.85:
            return self._preferred_device
        return "desktop" if self._preferred_device == "mobile" else "mobile"

    def pick_user_agent(self, device: str) -> str:
        if device == "mobile":
            return self.rng.choice(MODERN_MOBILE_UAS)
        return self.rng.choice(MODERN_DESKTOP_UAS)


class SecurityScannerBot(UserPersona):
    """
    Email security gateways (Proofpoint, Mimecast, etc.) that pre-click
    every link to check for malware.

    Two sub-populations (decided at user creation):
    - Instant/headless scanners (35%): click <5s, bot or Chrome UAs.
      Easily detected. Low engagement (~50%).
    - Privacy gateways (65%): Barracuda, Mimecast advanced.
      ALL events are delayed (5 min - 48h), mimicking EngagedHuman
      across every feature dimension. user_min, user_median, user_avg,
      device_consistency, email_client all match human distributions.
    """

    traffic_type = "scanner_bot"
    is_valid = False

    def __init__(self, email: str, rng: np.random.Generator):
        super().__init__(email, rng)
        self._is_gateway = rng.random() < 0.65
        if self._is_gateway:
            self._preferred_device = "desktop" if rng.random() < 0.60 else "mobile"

    def should_engage(self) -> bool:
        if self._is_gateway:
            return self.rng.random() < 0.35
        # Instant scanners: many links are whitelisted, only ~30% scanned
        return self.rng.random() < 0.30

    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        if self._is_gateway:
            # Close to EngagedHuman but slightly faster (automated processing).
            # mean=4.8 vs human 5.5 → median ~120 min vs ~245 min.
            # Subtle but learnable across many events per user.
            minutes = self.rng.lognormal(mean=4.8, sigma=1.1)
            minutes = np.clip(minutes, 5, 48 * 60)
            click_time = send_time + timedelta(minutes=minutes)
            hour = click_time.hour
            # Gateways process 24/7, weaker circadian pattern than humans
            if (hour < 7 or hour >= 23) and self.rng.random() > 0.30:
                shift_hours = (8 - hour) % 24
                minutes += shift_hours * 60
            minutes = np.clip(minutes, 5, 48 * 60)
            return int(minutes * 60 * 1000)
        return int(self.rng.uniform(100, 5000))

    def pick_device(self) -> str:
        if self._is_gateway:
            if self.rng.random() < 0.85:
                return self._preferred_device
            return "mobile" if self._preferred_device == "desktop" else "desktop"
        return self.rng.choice(["unknown", "desktop", "unknown", "unknown"])

    def pick_user_agent(self, device: str) -> str:
        if self._is_gateway:
            if device == "mobile":
                return self.rng.choice(MODERN_MOBILE_UAS)
            return self.rng.choice(MODERN_DESKTOP_UAS)
        # Instant scanners: mix of bot and headless
        if self.rng.random() < 0.40:
            return self.rng.choice(MODERN_DESKTOP_UAS)
        return self.rng.choice(BOT_UAS)

    def pick_email_client(self) -> str:
        if self._is_gateway:
            return self.rng.choice(EMAIL_CLIENTS)
        return "unknown"


class ClickFarmWorker(UserPersona):
    """
    Paid clickers, typically in South/Southeast Asia.

    Two sub-populations (decided at user creation):
    - Basic workers (30%): fast clickers, median ~18s, outdated UAs,
      mobile/tablet only. Easily caught.
    - Sophisticated workers (70%): use delay scripts + manual browsing.
      ALL events use human-like timing (minutes-to-hours), modern UAs,
      desktop/mobile mix, real email clients. Their user_min, user_median,
      device_consistency all match EngagedHuman.

    Active during 0-12 UTC (US night hours).
    """

    traffic_type = "click_farm"
    is_valid = False

    def __init__(self, email: str, rng: np.random.Generator):
        super().__init__(email, rng)
        self._sophisticated = rng.random() < 0.65
        if self._sophisticated:
            self._preferred_device = "mobile" if rng.random() < 0.65 else "desktop"

    def should_engage(self) -> bool:
        # Both types engage at EngagedHuman-like rates
        return self.rng.random() < 0.35

    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        if self._sophisticated:
            # Close to EngagedHuman but tighter variance (scripted delays).
            # sigma=0.9 vs human 1.2 → less natural spread per user.
            # Also slightly faster mean (mean=5.0 vs 5.5).
            minutes = self.rng.lognormal(mean=5.0, sigma=0.9)
            minutes = np.clip(minutes, 5, 48 * 60)
            click_time = send_time + timedelta(minutes=minutes)
            hour = click_time.hour
            # Farms work shifts — less avoidance of night hours than humans
            if (hour < 7 or hour >= 23) and self.rng.random() > 0.25:
                shift_hours = (8 - hour) % 24
                minutes += shift_hours * 60
            minutes = np.clip(minutes, 5, 48 * 60)
            return int(minutes * 60 * 1000)

        # Basic: lognormal centered ~18s
        seconds = self.rng.lognormal(mean=2.9, sigma=0.5)
        seconds = np.clip(seconds, 5, 90)
        return int(seconds * 1000)

    def pick_device(self) -> str:
        if self._sophisticated:
            if self.rng.random() < 0.85:
                return self._preferred_device
            return "desktop" if self._preferred_device == "mobile" else "mobile"
        return "mobile" if self.rng.random() < 0.80 else "tablet"

    def pick_user_agent(self, device: str) -> str:
        if self._sophisticated:
            if device == "desktop":
                return self.rng.choice(MODERN_DESKTOP_UAS)
            return self.rng.choice(MODERN_MOBILE_UAS)
        if device == "tablet":
            return self.rng.choice(CLICK_FARM_TABLET_UAS)
        return self.rng.choice(CLICK_FARM_UAS)

    def pick_email_client(self) -> str:
        if self._sophisticated:
            return self.rng.choice(EMAIL_CLIENTS)
        return self.rng.choice(INVALID_EMAIL_CLIENTS)


class DisposableEmailUser(UserPersona):
    """
    Signed up with throwaway address to grab a freebie.
    Almost never engages (5%). When they do, timing is lognormal
    similar to casual humans -- they're real people, just using junk
    addresses. Their per-user timing aggregates overlap heavily
    with CasualHuman.
    """

    traffic_type = "disposable"
    is_valid = False

    def should_engage(self) -> bool:
        return self.rng.random() < 0.05

    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        # Same distribution shape as CasualHuman -- these are real
        # people, just using throwaway addresses
        minutes = self.rng.lognormal(mean=6.0, sigma=1.4)
        minutes = np.clip(minutes, 10, 7 * 24 * 60)
        return int(minutes * 60 * 1000)

    def pick_device(self) -> str:
        return self.rng.choice(["mobile", "desktop", "tablet"])

    def pick_user_agent(self, device: str) -> str:
        # Modern browsers -- real people
        all_uas = MODERN_DESKTOP_UAS + MODERN_MOBILE_UAS
        return self.rng.choice(all_uas)

    def pick_email_client(self) -> str:
        return self.rng.choice(EMAIL_CLIENTS)


class HoneypotAddress(UserPersona):
    """
    Spam trap addresses (noreply@, abuse@, postmaster@).
    NEVER engage. If you're sending to these, you're on a bad list.
    """

    traffic_type = "honeypot"
    is_valid = False

    def should_engage(self) -> bool:
        return False

    def time_to_click_ms(self, send_time: datetime) -> Optional[int]:
        return None

    def pick_device(self) -> str:
        return "unknown"

    def pick_user_agent(self, device: str) -> str:
        return ""

    def generate_engagement(self, send_time: datetime) -> Optional[dict]:
        # Override parent -- honeypots never produce events
        return None


# Map config keys to classes
PERSONA_CLASSES = {
    "engaged_human": EngagedHuman,
    "casual_human": CasualHuman,
    "scanner_bot": SecurityScannerBot,
    "click_farm": ClickFarmWorker,
    "disposable": DisposableEmailUser,
    "honeypot": HoneypotAddress,
}
