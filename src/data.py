"""Bank customer churn data: 10,000 customers of a European retail bank."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/Churn_Modelling.csv"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "churn_modelling.csv"
TARGET = "Exited"
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary",
           "balance_to_salary", "zero_balance", "products_per_tenure"]
BINARY = ["HasCrCard", "IsActiveMember"]
CATEGORICAL = ["Geography", "Gender"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(DATA_URL, path)
    df = pd.read_csv(path).drop(columns=["RowNumber", "CustomerId", "Surname"])  # identifiers, not features
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["balance_to_salary"] = df["Balance"] / df["EstimatedSalary"].clip(lower=1)
    df["zero_balance"] = (df["Balance"] == 0).astype(int)
    df["products_per_tenure"] = df["NumOfProducts"] / (df["Tenure"] + 1)
    return df
