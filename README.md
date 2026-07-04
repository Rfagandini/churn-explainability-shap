# Weekly churn explainability (Random Forest + SHAP)

This project tries to explain a subscription service's weekly churn rate by breaking it
down into signed contributions from the different drivers, so that a non-technical
retention team can read it too, not only data scientists.

I built it as a technical assessment for a Data Scientist position (GlowBox / digitalpills.it).
The notebook is written in Italian, while the code and the column names are in English.

## The problem

GlowBox is a monthly subscription box that operates in two markets (DE and FR). Subscribers
are split into six tenure cohorts, from Trial to Long-Term. Every week the retention team
looks at the churn rate

```
churn_rate = cancellations / active_subscribers(t-1)
```

which moves a lot from week to week and from cohort to cohort, but it is hard to say why.
The goal is a weekly breakdown that shows which drivers are pushing churn up or down, and
roughly by how much.

## Approach

- Data. A panel of market x tenure_cohort x delivery_week, around 1,250 rows, covering
  payments, product quality, logistics and subscriber composition (acquisition channel,
  preferences, payment method).
- Model. A RandomForestRegressor weighted by cohort size (active_subscribers). I evaluate it
  on a time-based split, training on the earlier weeks and testing on the most recent ones,
  so the temporal order is respected. It beats a naive baseline by about 3.7x on weighted MAE.
- Explainability. TreeSHAP turns each prediction into an additive breakdown, the base value
  plus the sum of the driver contributions. I read the contributions per cohort, with tenure
  held fixed, and express them in percentage points, so the team can see what moved churn for
  each segment in a given week.

## Main finding

Tenure dominates every other driver, roughly 14x the next one. The raw correlations between
the composition features and churn look strong, but they seem to be mostly a tenure effect.
It looks like a Simpson's paradox, for example pay_method_no_transaction correlates about
-0.61 overall but +0.33 within a cohort. For this reason I keep tenure in the model to
control for it, and then read SHAP within each cohort to surface the operational signals.
These signals are real but small, and I read them as associations rather than causal effects.

## Repository structure

```
explainability.ipynb        main notebook (outputs are saved, so it renders on GitHub)
explainability data.csv      the panel dataset
pyproject.toml / uv.lock     environment, managed with uv
```

## Running it

The environment is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter lab
```

Then open `explainability.ipynb` and run it top to bottom.

A note on Section 8. The interactive waterfall (a cohort dropdown and a week slider, one per
market) is a live Plotly figure, so it only shows up in a running kernel. I left a static
example waterfall next to it as a fallback for the GitHub preview.

## Notes

- The company's original brief is not included in this repository on purpose.
- The findings are exploratory and correlational. Section 9 of the notebook ("Scelte
  metodologiche e limiti") documents the assumptions and the limits in more detail.
