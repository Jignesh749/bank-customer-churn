from src.data import BINARY, CATEGORICAL, NUMERIC, TARGET, load_data
from src.model import xgboost


def test_data_and_features():
    df = load_data()
    assert len(df) == 10_000
    assert "Surname" not in df.columns  # no identifiers used as features
    assert df["zero_balance"].isin([0, 1]).all()


def test_model_ranks_churners_higher():
    df = load_data()
    X, y = df[NUMERIC + BINARY + CATEGORICAL], df[TARGET]
    m = xgboost().fit(X[:8000], y[:8000])
    p = m.predict_proba(X[8000:])[:, 1]
    assert p[y[8000:] == 1].mean() > p[y[8000:] == 0].mean() + 0.15
