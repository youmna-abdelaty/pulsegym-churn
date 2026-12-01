# PulseGym Churn Prediction

Predicts which active PulseGym memberships (`2026-09-30`, ending Oct–Nov 2026) are likely to cancel upon renewal, using a leakage-free snapshot pipeline and logistic regression.

## Files Included

* `PulseGym_churn.ipynb` — Full workflow covering data cleaning, label verification, leak-free snapshot feature engineering (`<= S`), time-split and member-grouped validation, churn drivers, and scoring.
* `predictions.csv` — Final churn predictions (`membership_id`, `will_cancel`, `probability`) for 330 active memberships at threshold `0.35` (72 flagged, 21.8%).
* `requirements.txt` — Python dependencies.

## Key Highlights

* **No Time Travel:** Training snapshots mirror the scoring setup (active on date `S`, ending 1–61 days later), using only events dated on or before `S` and strictly prior membership renewal history.
* **Validation & Model:** Evaluated via a purged time split and 5-fold `GroupKFold` by member. Logistic regression (~0.89 ROC-AUC, ~0.68–0.69 F1) matched gradient boosting while remaining simple and interpretable.
* **Main Drivers:** Recent visit drop-offs, failed payments on the current membership, newer/first-time memberships, monthly plans, and support tickets during the current membership.

## How to Run

```bash
pip install -r requirements.txt
```

Place the seven raw CSV files in a `data/` folder next to `PulseGym_churn.ipynb` and run the notebook from top to bottom.