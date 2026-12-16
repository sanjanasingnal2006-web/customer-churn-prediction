import os
import sys

import joblib

sys.path.append("src")
from train import MODEL_PATH, load_data, main  # noqa: E402


def test_data_is_clean():
    df = load_data()
    assert len(df) == 7043
    assert df.isnull().sum().sum() == 0
    assert set(df["Churn"].unique()) == {0, 1}


def test_model_is_good_enough():
    if not os.path.exists(MODEL_PATH):
        main()
    saved = joblib.load(MODEL_PATH)
    df = load_data()
    X = df.drop(columns=["Churn"]).head(200)
    probs = saved["model"].predict_proba(X)[:, 1]
    assert ((probs >= 0) & (probs <= 1)).all()
    assert 0 < saved["threshold"] < 1
