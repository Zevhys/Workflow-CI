"""Latih RandomForest Telco Churn dengan MLflow autolog, untuk dijalankan `mlflow run`.

Tidak memaksa tracking URI: mengikuti MLFLOW_TRACKING_URI. Bila dijalankan lewat
`mlflow run`, skrip ikut run yang sudah dibuat (MLFLOW_RUN_ID) dan tidak membuat run kedua.
"""
import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

DEFAULT_DATA_DIR = str(Path(__file__).resolve().parent / "telco_churn_preprocessing")
RANDOM_STATE = 42


def load_data(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Baca train.csv dan test.csv, pisahkan kolom `target`."""
    train = pd.read_csv(Path(data_dir) / "train.csv")
    test = pd.read_csv(Path(data_dir) / "test.csv")
    return (
        train.drop(columns="target"),
        test.drop(columns="target"),
        train["target"],
        test["target"],
    )


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args(argv)

    mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True)
    X_train, X_test, y_train, y_test = load_data(args.data_dir)
    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        print(f"Akurasi data uji: {model.score(X_test, y_test):.4f}")
    print("run_id:", run.info.run_id)
    return run.info.run_id


if __name__ == "__main__":
    main()
