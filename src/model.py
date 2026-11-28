from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import BINARY, CATEGORICAL, NUMERIC


def _prep():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def logistic():
    return Pipeline([("prep", _prep()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])


def xgboost():
    return Pipeline([("prep", _prep()), ("clf", XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=3.9, eval_metric="auc", random_state=42))])
