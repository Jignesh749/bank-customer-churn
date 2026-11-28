"""Train churn models, explain them, and build a retention targeting plan.

Usage:  python train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.data import BINARY, CATEGORICAL, NUMERIC, TARGET, load_data
from src.model import logistic, xgboost

ROOT = Path(__file__).resolve().parent
REPORTS, MODELS = ROOT / "reports", ROOT / "models"

# Retention campaign assumptions (stated in README)
CUSTOMER_VALUE = 1_000   # profit lost when a customer leaves ($)
OFFER_COST = 100         # cost of a retention offer ($)
OFFER_SUCCESS = 0.30     # share of would-be churners the offer keeps


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load_data()
    X, y = df[NUMERIC + BINARY + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Churn rate: {y.mean():.1%} of {len(df):,} customers")

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {}
    for name, model in {"logistic_regression": logistic(), "xgboost": xgboost()}.items():
        cv_auc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        results[name] = {"cv_roc_auc": round(cv_auc.mean(), 3), "test_roc_auc": round(roc_auc_score(y_te, p), 3),
                         "test_pr_auc": round(average_precision_score(y_te, p), 3)}
    model, proba = model, p  # xgboost

    # Lift / targeting: rank customers by churn risk, compute campaign profit by depth
    ranked = pd.DataFrame({"y": y_te.values, "p": proba}).sort_values("p", ascending=False).reset_index(drop=True)
    rows = []
    for pct in range(5, 101, 5):
        top = ranked.head(int(len(ranked) * pct / 100))
        churners = top.y.sum()
        profit = churners * OFFER_SUCCESS * CUSTOMER_VALUE - len(top) * OFFER_COST
        rows.append({"target_top_pct": pct, "customers": len(top), "churners_reached": int(churners),
                     "share_of_all_churners_pct": round(100 * churners / ranked.y.sum(), 1),
                     "campaign_profit": int(profit)})
    plan = pd.DataFrame(rows)
    plan.to_csv(REPORTS / "targeting_plan.csv", index=False)
    best = plan.loc[plan.campaign_profit.idxmax()]
    results["targeting"] = {
        "best_target_top_pct": int(best.target_top_pct),
        "churners_reached_pct": float(best.share_of_all_churners_pct),
        "campaign_profit_on_test_set": int(best.campaign_profit),
        "profit_if_everyone_targeted": int(plan.iloc[-1].campaign_profit),
        "lift_top_10pct": round(ranked.head(len(ranked) // 10).y.mean() / ranked.y.mean(), 2),
    }
    print(json.dumps(results, indent=2))
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(plan.target_top_pct, plan.campaign_profit / 1e3, marker="o")
    ax.axvline(best.target_top_pct, ls="--", color="grey")
    ax.set_xlabel("Customers targeted (top % by churn risk)")
    ax.set_ylabel("Campaign profit ($K, test set)")
    ax.set_title("Who should get a retention offer?")
    fig.tight_layout()
    fig.savefig(REPORTS / "targeting_profit.png", dpi=110)

    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(X_te)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_summary.png", dpi=110, bbox_inches="tight")

    # Segment view for the business
    seg = df.assign(age_band=pd.cut(df.Age, [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", "60+"]))
    seg.groupby(["Geography", "age_band"], observed=True)[TARGET].mean().unstack().round(3).to_csv(REPORTS / "churn_by_geo_age.csv")
    seg.groupby(["NumOfProducts", "IsActiveMember"])[TARGET].agg(["mean", "size"]).round(3).to_csv(REPORTS / "churn_by_products_activity.csv")
    joblib.dump(model, MODELS / "churn_model.joblib")


if __name__ == "__main__":
    main()
