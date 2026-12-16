**Out-of-sample: 3,124 matches, 9 seasons (2018-19 → 2026-27).** Lower log loss is better.

| Model | Log loss | Brier | RPS | Accuracy |
| --- | --- | --- | --- | --- |
| Closing line (de-vigged) | 0.9589 | 0.5681 | 0.1958 | 0.5474 |
| Blend (Elo + DC + GBDT) | 0.9789 | 0.5819 | 0.2023 | 0.5291 |
| Elo + softmax | 0.9808 | 0.5830 | 0.2026 | 0.5323 |
| Gradient boosting | 0.9932 | 0.5908 | 0.2056 | 0.5224 |
| Dixon-Coles | 0.9963 | 0.5937 | 0.2080 | 0.5109 |
| Base rates | 1.0691 | 0.6471 | 0.2338 | 0.4373 |

Gap to the closing line: **+0.0200** log loss (95% CI +0.0139 to +0.0261). Not statistically distinguishable from the market — by design.

| Club | Projected pts | Title | Top 4 | Relegated |
| --- | --- | --- | --- | --- |
| Arsenal | 82.48 | 87.9% | 99.8% | 0.0% |
| Man City | 71.67 | 8.3% | 89.1% | 0.0% |
| Brighton | 66.66 | 2.1% | 65.7% | 0.0% |
| Brentford | 64.47 | 1.0% | 50.8% | 0.0% |
| Liverpool | 62.15 | 0.4% | 34.4% | 0.0% |
| Hull | 60.25 | 0.1% | 23.6% | 0.0% |