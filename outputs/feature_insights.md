# Feature Analysis Insights

## Top 10 Features (by SHAP impact)

1. **user_avg_time_to_click** (mean |SHAP| = 1.8327)
2. **user_median_time_to_click** (mean |SHAP| = 0.8284)
3. **user_std_time_to_click** (mean |SHAP| = 0.4051)
4. **user_min_time_to_click** (mean |SHAP| = 0.3263)
5. **user_max_time_to_click** (mean |SHAP| = 0.2509)
6. **is_mobile_ua** (mean |SHAP| = 0.1561)
7. **user_total_events** (mean |SHAP| = 0.1477)
8. **user_temporal_consistency** (mean |SHAP| = 0.1420)
9. **email_entropy** (mean |SHAP| = 0.1404)
10. **user_business_hours_ratio** (mean |SHAP| = 0.1187)

## Feature Ablation Results

| Category      |      AUC |         Drop |   Features Removed |
|:--------------|---------:|-------------:|-------------------:|
| Behavioral    | 0.845892 |  0.0998943   |                 18 |
| Email Quality | 0.940763 |  0.00502339  |                 11 |
| User Agent    | 0.944538 |  0.00124809  |                 10 |
| Campaign      | 0.945041 |  0.000745192 |                  6 |
| Temporal      | 0.945848 | -6.16383e-05 |                 14 |

## Error Summary

- False Positives: 1,152
- False Negatives: 540
- Error Rate: 11.1%