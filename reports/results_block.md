**Out-of-sample: 3,134 matches, 9 seasons (2018-19 → 2026-27).** Lower log loss is better.

| Model | Log loss | Brier | RPS | Accuracy |
| --- | --- | --- | --- | --- |
| Closing line (de-vigged) | 0.9586 | 0.5679 | 0.1957 | 0.5475 |
| Blend (Elo + DC + GBDT) | 0.9786 | 0.5817 | 0.2022 | 0.5310 |
| Elo + softmax | 0.9804 | 0.5827 | 0.2025 | 0.5325 |
| Gradient boosting | 0.9935 | 0.5908 | 0.2056 | 0.5217 |
| Dixon-Coles | 0.9957 | 0.5933 | 0.2078 | 0.5112 |
| Base rates | 1.0689 | 0.6470 | 0.2338 | 0.4378 |

Gap to the closing line: **+0.0201** log loss (95% CI +0.0139 to +0.0262). Not statistically distinguishable from the market — by design.

| Club | Projected pts | Title | Top 4 | Relegated |
| --- | --- | --- | --- | --- |
| Arsenal | 83.17 | 87.0% | 99.9% | 0.0% |
| Man City | 73.01 | 10.0% | 93.2% | 0.0% |
| Brighton | 68.13 | 2.3% | 75.3% | 0.0% |
| Liverpool | 63.26 | 0.4% | 42.4% | 0.0% |
| Brentford | 61.30 | 0.2% | 29.3% | 0.0% |
| Hull | 58.83 | 0.1% | 16.9% | 0.0% |