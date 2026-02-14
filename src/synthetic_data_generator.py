"""
Generates labeled email engagement dataset for invalid click detection.

Creates a population of users (legit + invalid), runs email campaigns,
records who clicks what. Every event gets a ground truth label so you
can train supervised models.

Typical output: 10K users x 20 campaigns = ~50K events (not all users
engage with all campaigns -- engagement rate varies by persona).
"""
import hashlib
import string
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    DATA_DIR,
    DISPOSABLE_DOMAINS,
    HONEYPOT_PREFIXES,
    LEGIT_DOMAINS,
    N_CAMPAIGNS,
    N_USERS,
    PERSONA_DISTRIBUTION,
    RANDOM_SEED,
    START_DATE,
    END_DATE,
    VELOCITY_THRESHOLDS,
)
from src.user_personas import PERSONA_CLASSES, UserPersona


# --- Name pools for realistic email generation ---
FIRST_NAMES = [
    "james", "mary", "robert", "patricia", "john", "jennifer", "michael",
    "linda", "david", "elizabeth", "william", "barbara", "richard", "susan",
    "joseph", "jessica", "thomas", "sarah", "christopher", "karen", "charles",
    "lisa", "daniel", "nancy", "matthew", "betty", "anthony", "margaret",
    "mark", "sandra", "donald", "ashley", "steven", "kimberly", "paul",
    "emily", "andrew", "donna", "joshua", "michelle", "kevin", "carol",
    "brian", "amanda", "george", "dorothy", "timothy", "melissa", "ronald",
    "deborah", "jason", "stephanie", "edward", "rebecca", "ryan", "sharon",
    "jacob", "laura", "gary", "cynthia", "nicholas", "kathleen", "eric",
    "amy", "jonathan", "angela", "stephen", "shirley", "larry", "anna",
]

LAST_NAMES = [
    "smith", "johnson", "williams", "brown", "jones", "garcia", "miller",
    "davis", "rodriguez", "martinez", "hernandez", "lopez", "gonzalez",
    "wilson", "anderson", "thomas", "taylor", "moore", "jackson", "martin",
    "lee", "perez", "thompson", "white", "harris", "sanchez", "clark",
    "ramirez", "lewis", "robinson", "walker", "young", "allen", "king",
    "wright", "scott", "torres", "nguyen", "hill", "flores", "green",
    "adams", "nelson", "baker", "hall", "rivera", "campbell", "mitchell",
    "carter", "roberts", "gomez", "phillips", "evans", "turner", "diaz",
]

# Campaign subjects -- just for flavor, doesn't affect ML features
CAMPAIGN_SUBJECTS = [
    "Spring Sale - 40% Off Everything",
    "Your Weekly Newsletter",
    "New Product Launch: Check It Out",
    "Exclusive Member Discount Inside",
    "Don't Miss Our Flash Sale",
    "Your Account Summary - January",
    "We Miss You! Come Back for 20% Off",
    "Breaking News in Your Industry",
    "Invitation: Upcoming Webinar",
    "Your Order Has Shipped",
    "Limited Time: Free Shipping Weekend",
    "Monthly Product Recommendations",
    "Important Account Update",
    "Holiday Gift Guide 2024",
    "Customer Appreciation Event",
    "New Feature Announcement",
    "Your Subscription Renewal",
    "Survey: Help Us Improve",
    "End of Season Clearance",
    "Welcome to Our Community",
]


class EmailEngagementDataGenerator:
    """
    Generates fake email campaign data with known validity labels.

    Creates population of users (mix of real people and bots), sends them
    email campaigns, records who clicks what. Each event gets labeled for
    supervised ML training.

    Default: 10K users, 75% legit / 25% invalid (realistic industry ratio).

    Example:
        gen = EmailEngagementDataGenerator(n_users=10000, n_campaigns=20)
        df = gen.generate_events()  # ~50K labeled events
    """

    def __init__(
        self,
        n_users: int = N_USERS,
        n_campaigns: int = N_CAMPAIGNS,
        invalid_ratio: float = 0.25,
        seed: int = RANDOM_SEED,
    ):
        self.n_users = n_users
        self.n_campaigns = n_campaigns
        self.invalid_ratio = invalid_ratio
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.users: list[UserPersona] = []
        self.campaigns: list[dict] = []

    def _generate_email(self, user_id: int, persona_type: str) -> str:
        """
        Generates john.smith123@gmail.com style addresses for legit users.
        Dispatches to specialized generators for invalid traffic types.
        """
        if persona_type == "disposable":
            return self._generate_disposable_email(user_id)
        if persona_type == "honeypot":
            return self._generate_honeypot_email(user_id)

        first = self.rng.choice(FIRST_NAMES)
        last = self.rng.choice(LAST_NAMES)

        # Pick a domain weighted by market share
        domains = list(LEGIT_DOMAINS.keys())
        weights = list(LEGIT_DOMAINS.values())
        domain = self.rng.choice(domains, p=weights)

        # Vary the format: first.last, firstlast, first.last123, first_last
        fmt = self.rng.choice(["dot", "concat", "dot_num", "underscore"])
        if fmt == "dot":
            local = f"{first}.{last}"
        elif fmt == "concat":
            local = f"{first}{last}"
        elif fmt == "dot_num":
            num = self.rng.integers(1, 999)
            local = f"{first}.{last}{num}"
        else:
            local = f"{first}_{last}"

        # Append user_id hash suffix to guarantee uniqueness
        suffix = hashlib.md5(str(user_id).encode()).hexdigest()[:4]
        return f"{local}{suffix}@{domain}"

    def _generate_disposable_email(self, user_id: int) -> str:
        """x7k9m2n4p1@tempmail.com -- random chars, throwaway domain."""
        chars = string.ascii_lowercase + string.digits
        local = "".join(self.rng.choice(list(chars)) for _ in range(12))
        domain = self.rng.choice(DISPOSABLE_DOMAINS)
        return f"{local}@{domain}"

    def _generate_honeypot_email(self, user_id: int) -> str:
        """noreply@bigcorp.com, abuse@example.org -- trap addresses."""
        prefix = self.rng.choice(HONEYPOT_PREFIXES)
        domains = list(LEGIT_DOMAINS.keys())
        weights = list(LEGIT_DOMAINS.values())
        domain = self.rng.choice(domains, p=weights)
        # Add suffix for uniqueness
        suffix = hashlib.md5(str(user_id).encode()).hexdigest()[:3]
        return f"{prefix}{suffix}@{domain}"

    _RESIDENTIAL_PREFIXES = [24, 47, 50, 66, 68, 71, 73, 76, 96, 98,
                              108, 136, 142, 162, 172, 174, 184, 192, 198, 209]

    def _generate_ip_address(self, persona_type: str, user: "UserPersona" = None) -> str:
        """
        Realistic IP ranges by persona, with overlap:
        - Click farms (basic): 85% Asian, 15% VPN residential
        - Click farms (sophisticated): 100% residential (VPN always on)
        - Bots (instant/headless): 90% datacenter, 10% residential proxy
        - Bots (privacy gateway): 100% residential (corporate networks)
        - Legit: US/EU residential
        """
        if persona_type == "click_farm":
            # Sophisticated workers always use residential VPN
            if user and hasattr(user, "_sophisticated") and user._sophisticated:
                prefix = self.rng.choice(self._RESIDENTIAL_PREFIXES)
            elif self.rng.random() < 0.15:
                prefix = self.rng.choice(self._RESIDENTIAL_PREFIXES)
            else:
                prefix = self.rng.choice([103, 202, 180, 114, 175])
            return f"{prefix}.{self.rng.integers(0, 256)}.{self.rng.integers(0, 256)}.{self.rng.integers(1, 255)}"

        if persona_type == "scanner_bot":
            # Privacy gateways run on corporate networks (residential IPs)
            if user and hasattr(user, "_is_gateway") and user._is_gateway:
                prefix = self.rng.choice(self._RESIDENTIAL_PREFIXES)
            elif self.rng.random() < 0.10:
                prefix = self.rng.choice(self._RESIDENTIAL_PREFIXES)
            else:
                prefix = self.rng.choice([34, 35, 52, 54, 13, 18])
            return f"{prefix}.{self.rng.integers(0, 256)}.{self.rng.integers(0, 256)}.{self.rng.integers(1, 255)}"

        # Legit users: US/EU residential ranges
        prefix = self.rng.choice(self._RESIDENTIAL_PREFIXES)
        return f"{prefix}.{self.rng.integers(0, 256)}.{self.rng.integers(0, 256)}.{self.rng.integers(1, 255)}"

    def _create_user_population(self) -> list[UserPersona]:
        """
        Allocates users across persona types per PERSONA_DISTRIBUTION.
        Each user gets a unique email and their own RNG stream.
        """
        users = []
        user_id = 0

        for persona_type, fraction in PERSONA_DISTRIBUTION.items():
            count = int(self.n_users * fraction)
            persona_cls = PERSONA_CLASSES[persona_type]

            for _ in range(count):
                # Each user gets deterministic but unique randomness
                user_rng = np.random.default_rng(self.seed + user_id + 1)
                email = self._generate_email(user_id, persona_type)
                user = persona_cls(email=email, rng=user_rng)
                user._user_id = user_id
                user._persona_type = persona_type
                users.append(user)
                user_id += 1

        # If rounding left us short, pad with engaged_human
        while len(users) < self.n_users:
            user_rng = np.random.default_rng(self.seed + user_id + 1)
            email = self._generate_email(user_id, "engaged_human")
            user = PERSONA_CLASSES["engaged_human"](email=email, rng=user_rng)
            user._user_id = user_id
            user._persona_type = "engaged_human"
            users.append(user)
            user_id += 1

        return users

    def _create_campaigns(self) -> list[dict]:
        """
        20 campaigns spread across START_DATE to END_DATE.
        Each campaign has a send time during business hours (9am-2pm).
        """
        start = datetime.strptime(START_DATE, "%Y-%m-%d")
        end = datetime.strptime(END_DATE, "%Y-%m-%d")
        total_days = (end - start).days

        campaigns = []
        for i in range(self.n_campaigns):
            # Spread evenly across the date range
            day_offset = int(total_days * i / self.n_campaigns)
            send_date = start + timedelta(days=day_offset)

            # Random hour between 9am-2pm (typical campaign send times)
            send_hour = self.rng.integers(9, 15)
            send_minute = self.rng.integers(0, 60)
            send_time = send_date.replace(hour=send_hour, minute=send_minute, second=0)

            campaigns.append({
                "campaign_id": f"CAMP_{i + 1:04d}",
                "send_timestamp": send_time,
                "subject": CAMPAIGN_SUBJECTS[i % len(CAMPAIGN_SUBJECTS)],
            })

        return campaigns

    def _make_event_id(self, email: str, campaign_id: str, timestamp: datetime) -> str:
        raw = f"{email}|{campaign_id}|{timestamp.isoformat()}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _email_hash(self, email: str) -> str:
        return hashlib.sha256(email.encode()).hexdigest()

    def _velocity_category(self, ms: int) -> str:
        if ms < VELOCITY_THRESHOLDS["instant"]:
            return "instant"
        if ms < VELOCITY_THRESHOLDS["fast"]:
            return "fast"
        if ms < VELOCITY_THRESHOLDS["normal"]:
            return "normal"
        return "slow"

    def generate_events(self) -> pd.DataFrame:
        """
        Main entry point. Creates users, runs campaigns, collects events.
        Returns DataFrame with all features + labels.
        """
        print(f"Creating {self.n_users:,} users...")
        self.users = self._create_user_population()

        print(f"Setting up {self.n_campaigns} campaigns...")
        self.campaigns = self._create_campaigns()

        events = []
        for campaign in tqdm(self.campaigns, desc="Running campaigns"):
            for user in self.users:
                engagement = user.generate_engagement(campaign["send_timestamp"])
                if engagement is None:
                    continue

                send_ts = campaign["send_timestamp"]
                event_ts = send_ts + timedelta(milliseconds=engagement["time_to_event_ms"])
                event_id = self._make_event_id(user.email, campaign["campaign_id"], event_ts)

                hour = event_ts.hour
                dow = event_ts.weekday()

                event = {
                    # Identifiers
                    "event_id": event_id,
                    "email_address": user.email,
                    "email_hash": self._email_hash(user.email),
                    "campaign_id": campaign["campaign_id"],
                    # Timestamps
                    "send_timestamp": send_ts,
                    "event_timestamp": event_ts,
                    "time_to_event_ms": engagement["time_to_event_ms"],
                    # Technical context
                    "user_agent": engagement["user_agent"],
                    "ip_address": self._generate_ip_address(user._persona_type, user),
                    "device_type": engagement["device_type"],
                    "email_client": engagement["email_client"],
                    # Behavioral
                    "hour_of_day": hour,
                    "day_of_week": dow,
                    "is_weekend": dow >= 5,
                    "is_business_hours": (9 <= hour < 17) and (dow < 5),
                    # Email quality
                    "domain": user.domain,
                    "disposable_domain": user.domain in DISPOSABLE_DOMAINS,
                    # Derived
                    "click_velocity_category": self._velocity_category(engagement["time_to_event_ms"]),
                    "time_since_send_hours": engagement["time_to_event_ms"] / 3_600_000,
                    # Labels
                    "is_valid": user.is_valid,
                    "traffic_type": user.traffic_type,
                }
                events.append(event)

        df = pd.DataFrame(events)

        # Sort by event time for realistic ordering
        df = df.sort_values("event_timestamp").reset_index(drop=True)

        print(f"\nGenerated {len(df):,} engagement events")
        print(f"  Valid: {df['is_valid'].sum():,} ({df['is_valid'].mean():.1%})")
        print(f"  Invalid: {(~df['is_valid']).sum():,} ({(~df['is_valid']).mean():.1%})")

        return df

    def save(self, df: pd.DataFrame, prefix: str = "email_engagement_events") -> dict:
        """
        Writes parquet + CSV to DATA_DIR. Returns dict of file paths and sizes.
        """
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        parquet_path = DATA_DIR / f"{prefix}.parquet"
        csv_path = DATA_DIR / f"{prefix}.csv"

        df.to_parquet(parquet_path, index=False, engine="pyarrow")
        df.to_csv(csv_path, index=False)

        parquet_mb = parquet_path.stat().st_size / 1_048_576
        csv_mb = csv_path.stat().st_size / 1_048_576

        print(f"\nSaved:")
        print(f"  {parquet_path} ({parquet_mb:.1f} MB)")
        print(f"  {csv_path} ({csv_mb:.1f} MB)")

        return {
            "parquet": str(parquet_path),
            "csv": str(csv_path),
            "parquet_mb": parquet_mb,
            "csv_mb": csv_mb,
        }
