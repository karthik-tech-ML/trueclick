# TrueClick Invalid Click Classifier - Model Card

## Model Details
- **Model type**: XGBoost Binary Classifier
- **Version**: v1.0
- **Framework**: XGBoost 2.0.3
- **Task**: Score email engagement events as valid (human) or invalid (bot/click farm)

## Intended Use
Real-time scoring for email marketing platforms to filter engagement metrics.
Flags invalid clicks so attribution models and campaign analytics only count real humans.

## Training Data
- **Source**: Synthetic dataset (Phase 1 generator)
- **Date range**: Jan-May 2024
- **Invalid ratio**: 25% of user population (10% scanner bots, 7.5% click farms, 5% disposable, 2.5% honeypots)
- **Features**: 60+ engineered features across 5 categories

## Performance Metrics

*Auto-populated after running notebook 05.*

- ROC-AUC: _pending_
- Precision-Recall AUC: _pending_
- F1 Score: _pending_
- Precision @ 90% Recall: _pending_
- Recall @ 95% Precision: _pending_

## Model Architecture

XGBoost with 300 trees (early stopped), max depth 6.

Key hyperparameters:
- learning_rate: 0.1
- subsample: 0.8
- colsample_bytree: 0.8
- min_child_weight: 3
- scale_pos_weight: 3 (handles class imbalance)

## Key Features

Top signals (by SHAP importance):
1. `time_to_click_seconds` - Bots click in ms, humans in hours
2. `log_time_to_click` - Log-scaled timing for better separation
3. `user_avg_time_to_click` - Per-user behavioral consistency
4. `user_rank_in_campaign` - Bots are always first to click
5. `is_bot_ua` - User agent string analysis

## Known Limitations

- **Synthetic data** - Trained on simulated patterns, not real-world traffic. Actual bot behavior is more diverse.
- **Timing gap** - Real click farms are evolving to add human-like delays. Current model catches 5-60s clickers but may miss slower farms.
- **Cold start** - Behavioral features need history. First-time senders get weaker signals (no user_* features populated).
- **No network features** - Doesn't use IP geolocation, ASN data, or device fingerprinting (all of which would help in production).

## Bias Considerations

- Free email domains (gmail, yahoo) are not penalized vs corporate
- Mobile-first users are not discriminated against
- International users with different timezone patterns may get slightly different scores
- The model uses behavioral patterns, not demographic signals

## Recommended Thresholds

| Use Case | Threshold | Effect |
|----------|-----------|--------|
| Balanced | 0.5 | Default precision/recall tradeoff |
| Aggressive filtering | 0.3 | Catches more invalid traffic, more false positives |
| Conservative filtering | 0.7 | Minimizes false positives, misses some invalid traffic |

## Monitoring

- Track score distribution monthly -- drift means new bot patterns
- Retrain if AUC drops below 0.90 on holdout
- Update persona models when new invalid traffic types appear
