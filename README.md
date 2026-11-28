# Bank Customer Churn: Prediction, Explanation and a Retention Plan

Predicts which retail-bank customers are about to leave, explains why, and turns the model into a **profitable retention campaign**: who to call, how many, and what it's worth.

![Campaign profit by targeting depth](reports/targeting_profit.png)

## Data

[Bank Customer Churn](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) dataset: 10,000 customers of a European bank (France, Germany, Spain), of whom **20.4% left**. Features cover credit score, age, tenure, balance, number of products, credit card, active-member flag and estimated salary. Identifiers (surname, customer ID) are dropped so the model can't use them.

**Engineered features:** balance-to-salary ratio, zero-balance flag, products per year of tenure.

## Results (held-out 20% test set)

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Logistic regression | 0.766 | 0.776 | 0.467 |
| **XGBoost** | **0.863** | **0.866** | **0.718** |

The top 10% of customers by predicted risk churn at **4.15×** the average rate.

## From model to money

Assumptions (easy to change in `train.py`): a lost customer costs **$1,000** in profit, a retention offer costs **$100**, and it saves **30%** of the churners who receive it.

| Strategy | Campaign profit on 2,000 test customers |
|---|---|
| Offer everyone | **−$77,900** |
| **Offer the top 15% riskiest (model-targeted)** | **+$36,300**, reaching 54% of all churners |

Targeting turns a money-losing blanket campaign into a profitable one.

## What drives churn

![SHAP summary](reports/shap_summary.png)

- **Age** is the strongest driver. Churn peaks at ages 51–60, reaching **70% in Germany**.
- **Number of products:** 2 products is the sweet spot (5.6–9.9% churn). Customers with 3–4 products churn at **75–100%**, which suggests aggressive cross-selling backfires.
- **Inactive members** with a single product churn at 36.7%, double the rate of active ones (18.9%).
- **Germany** churns more than France and Spain in every age group.

**Recommendations:** proactive outreach to inactive 45–60-year-old customers, especially in Germany; review the 3–4 product bundles; and nudge single-product customers toward a second product.

## App

```bash
streamlit run app.py
```

Enter a customer profile to see their churn probability and a suggested action.

## Run it yourself

```bash
pip install -r requirements.txt
python train.py     # trains, writes reports/ (metrics, SHAP, targeting plan, segment tables)
pytest -q
streamlit run app.py
```

## Tech stack

Python · pandas · scikit-learn · XGBoost · SHAP · Matplotlib · Streamlit · pytest

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
