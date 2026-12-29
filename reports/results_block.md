**Out-of-sample: 3,144 matches, 9 seasons (2018-19 → 2026-27).** Lower log loss is better.

| Model | Log loss | Brier | RPS | Accuracy |
| --- | --- | --- | --- | --- |
| Closing line (de-vigged) | 0.9588 | 0.5681 | 0.1957 | 0.5477 |
| Blend (Elo + DC + GBDT) | 0.9789 | 0.5819 | 0.2022 | 0.5302 |
| Elo + softmax | 0.9808 | 0.5830 | 0.2026 | 0.5324 |
| Gradient boosting | 0.9936 | 0.5909 | 0.2056 | 0.5184 |
| Dixon-Coles | 0.9958 | 0.5935 | 0.2078 | 0.5111 |
| Base rates | 1.0691 | 0.6471 | 0.2338 | 0.4373 |

Gap to the closing line: **+0.0201** log loss (95% CI +0.0140 to +0.0261). Not statistically distinguishable from the market — by design.

| Club | Projected pts | Title | Top 4 | Relegated |
| --- | --- | --- | --- | --- |
| Arsenal | 81.54 | 77.1% | 99.9% | 0.0% |
| Man City | 74.48 | 16.9% | 96.0% | 0.0% |
| Brighton | 70.45 | 5.3% | 87.0% | 0.0% |
| Liverpool | 63.24 | 0.4% | 42.3% | 0.0% |
| Brentford | 59.90 | 0.1% | 20.7% | 0.0% |
| Aston Villa | 59.75 | 0.1% | 20.3% | 0.0% |