# TrueClick - Email Engagement Invalid Click Detection

See your real engagement rates. Separates genuine clicks from bots, click farms,
and disposable addresses that inflate your metrics and waste your budget.

## The Problem

20-30% of email "engagement" is fake. Security scanners auto-click links in
milliseconds. Click farms get paid pennies per click. Disposable emails inflate
list sizes but never convert.

This breaks attribution models, wastes ad spend, and trains your ML systems on
garbage data.

## What We Built

Synthetic dataset generator with realistic invalid traffic patterns, plus
an XGBoost classifier that detects invalid clicks with 0.946 test AUC on
completely unseen users (user-level split, no data leakage).

- **10K users**: mix of engaged humans, casual readers, and 4 invalid traffic types
- **20 email campaigns** over 5 months
- **50K labeled engagement events** with ground truth

Since real invalid traffic data is proprietary, we modeled behavioral patterns from
published security research and industry reports. Invalid personas include
sub-populations (65% of scanners/farms) that deliberately mimic human timing,
device patterns, and circadian rhythms — forcing the model to learn subtle
multi-dimensional signals rather than relying on trivial separators.

### User Types

| Type | % of Users | Engagement Rate | Click Speed | Signal |
|------|-----------|----------------|-------------|--------|
| Engaged Human | 37.5% | 35% | 5s - 48hr | Normal patterns, 25% fast clickers |
| Casual Human | 37.5% | 15% | 1min - 7 days | Slow but real, 20% batch checkers |
| Scanner Bot | 10% | 30-35% | 5min - 48hr* | 65% gateway (near-human timing) |
| Click Farm | 7.5% | 35% | 5min - 48hr* | 65% sophisticated (near-human timing) |
| Disposable Email | 5% | 5% | 1min - 48hr | Throwaway domains |
| Honeypot | 2.5% | 0% | Never | Trap addresses |

*35% of scanners/farms retain obvious instant/fast patterns; 65% use subtle near-human distributions.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate dataset
cd notebooks
jupyter notebook 01_generate_data.ipynb

# Explore patterns
jupyter notebook 02_eda_analysis.ipynb
```

Or from Python:

```python
from src.synthetic_data_generator import EmailEngagementDataGenerator

gen = EmailEngagementDataGenerator(n_users=10000, n_campaigns=20)
df = gen.generate_events()
gen.save(df)
```

## Dataset Schema

Each event has 20+ features including:

- `time_to_event_ms` - Milliseconds from send to click (**key signal**)
- `hour_of_day` - Temporal patterns differ by traffic type
- `device_type` - Real users stick to 1-2 devices
- `user_agent` - Bots use outdated/suspicious signatures
- `disposable_domain` - Throwaway email flag
- `click_velocity_category` - instant/fast/normal/slow buckets
- `traffic_type` - Ground truth label for training

## Model Results

XGBoost classifier trained on 60 engineered features across 5 categories,
evaluated with strict user-level train/test splitting (no user appears in both).

| Metric | Value |
|--------|-------|
| Test ROC-AUC | 0.946 |
| Test PR-AUC | 0.981 |
| F1 Score | 0.927 |
| Precision | 0.904 |
| Recall | 0.952 |
| Optimal Threshold | 0.60 |

User-level splitting prevents behavioral feature leakage — per-user aggregates
(avg/median click time) are computed independently on train and test sets.
This is a harder but more realistic evaluation than random event-level splits,
where the same user's statistics leak across the boundary.

65% of scanner bots and click farm workers use near-human timing distributions,
forcing the model to combine weak signals across multiple feature dimensions.

### Feature Categories (60 total)

| Category | Count | Examples |
|----------|-------|---------|
| Temporal | 14 | log_time_to_click, cyclical hour/day, velocity, night flags |
| Behavioral | 18 | per-user click speed std, device consistency, engagement rate |
| User Agent | 10 | browser/OS extraction, bot keyword detection, suspicious tokens |
| Email Quality | 11 | Shannon entropy, consonant clusters, domain classification |
| Campaign | 7 | sequence number, engagement rate, user rank percentile |

### Top 3 Features (by SHAP impact)

1. `user_avg_time_to_click` — mean click latency across all user events
2. `user_median_time_to_click` — per-user aggregate click latency
3. `user_std_time_to_click` — variance in click timing (bots are more consistent)

Behavioral features dominate: removing the 18 behavioral features drops AUC by
0.10, while removing any other category (temporal, UA, email, campaign) barely
moves it. This makes sense — sophisticated invalid traffic can mimic human timing
on individual clicks, but maintaining realistic variance and consistency across
10-20 interactions is much harder.

### Quick Start (Model)

```bash
# Generate data + features + train model
cd notebooks
jupyter notebook 03_feature_engineering.ipynb
jupyter notebook 04_model_training.ipynb

# Full evaluation with SHAP
jupyter notebook 05_model_evaluation.ipynb
jupyter notebook 06_feature_analysis.ipynb
```

From Python:

```python
from src.features.feature_pipeline import TrueClickFeatureEngine
from src.models.fraud_classifier import TrueClickClassifier

# Load and featurize
engine = TrueClickFeatureEngine()
X, y, df = engine.fit_transform(raw_df)

# Train
clf = TrueClickClassifier()
clf.train(X_train, y_train, X_val=X_val, y_val=y_val,
          feature_names=engine.get_feature_names())

# Predict
probas = clf.predict_proba(X_test)  # P(valid)
```

### Model Artifacts

Saved to `models/artifacts/`:
- `trueclick_xgboost_v1.joblib` — trained XGBoost model
- `trueclick_xgboost_v1.meta.json` — hyperparameters + feature names
- `feature_names.json` — ordered feature list
- `test_split.npz` — test set for reproducible evaluation

## API

Serve the model as a local endpoint:

```bash
pip install -r requirements.txt
uvicorn src.api:app --port 8000
```

Score events:

```bash
curl -X POST http://localhost:8000/predict/single \
  -H "Content-Type: application/json" \
  -d '{
    "event_id": "abc123",
    "email_address": "john.smith@gmail.invalid",
    "campaign_id": "CAMP_0001",
    "send_timestamp": "2024-01-15T10:30:00",
    "event_timestamp": "2024-01-15T14:22:00",
    "time_to_event_ms": 13920000,
    "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/120.0.0.0",
    "device_type": "desktop",
    "email_client": "Gmail"
  }'
```

Endpoints:
- `POST /predict` — batch scoring (send historical events per user for best accuracy)
- `POST /predict/single` — single event convenience endpoint
- `GET /health` — liveness + model metadata
- `GET /docs` — interactive Swagger UI (auto-generated by FastAPI)

## Key Findings

- **User-level splitting is essential.** Random event-level splits leak behavioral aggregates (same user in both train and test), inflating AUC to 0.99+. Splitting by user drops test AUC to 0.946 — a 0.05 gap that reveals how much the model relies on within-user consistency vs. generalizable patterns.
- **Behavioral aggregates dominate, but that's the real signal.** Feature ablation shows removing behavioral features (18 features) drops AUC by 0.10; removing any other category barely matters. This matches production reality where per-user history is the strongest fraud indicator.
- **Sophisticated invalid traffic needs subtle, not identical, distributions.** Gateway scanners and click farms use near-human timing (lognormal with slightly different mean/sigma), not identical. Identical distributions are unlearnable; slightly different ones create a realistic challenge that rewards multi-dimensional reasoning.

## Project Structure

```
trueclick/
├── src/
│   ├── config.py                       # Constants and distributions
│   ├── user_personas.py                # Behavioral models for 6 user types
│   ├── synthetic_data_generator.py     # Dataset creation engine
│   ├── features/
│   │   ├── temporal_features.py        # 14 timing features
│   │   ├── user_agent_features.py      # 10 UA features
│   │   ├── email_quality_features.py   # 11 email features
│   │   ├── behavioral_features.py      # 18 per-user aggregates
│   │   ├── campaign_features.py        # 7 campaign context features
│   │   └── feature_pipeline.py         # Orchestrator: fit/transform
│   ├── api.py                          # FastAPI serving endpoint
│   ├── models/
│   │   ├── fraud_classifier.py         # XGBoost wrapper: train/save/load
│   │   └── model_evaluator.py          # Metrics, SHAP, plots
│   └── utils/
│       └── data_loader.py              # Data loading helpers
├── data/
│   └── email_engagement_events.parquet
├── models/
│   └── artifacts/                      # Saved model + metadata
├── notebooks/
│   ├── 01_generate_data.ipynb
│   ├── 02_eda_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_feature_analysis.ipynb
├── outputs/
│   ├── eda_plots/
│   ├── model_plots/                    # ROC, PR, SHAP, confusion matrix
│   ├── evaluation_report.md
│   ├── feature_insights.md
│   └── MODEL_CARD.md
└── tests/
    ├── test_user_personas.py           # Persona behavior + sub-population tests
    ├── test_data_generator.py          # Data integrity tests
    ├── test_features.py                # Feature pipeline tests
    ├── test_model.py                   # Model training/save/load tests
    └── test_api.py                    # API endpoint tests
```

## Running Tests

```bash
cd trueclick
pytest tests/ -v   # 112 tests
```
