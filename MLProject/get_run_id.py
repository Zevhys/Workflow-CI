"""Cetak run_id MLflow terbaru (berdasarkan start_time) dari semua experiment aktif.

Dipakai CI untuk menentukan run yang baru saja dilatih:
    python MLProject/get_run_id.py --tracking-uri file:$PWD/mlruns
"""
import argparse
import os

from mlflow.tracking import MlflowClient


def latest_run_id(tracking_uri: str) -> str:
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_ids = [e.experiment_id for e in client.search_experiments()]
    runs = client.search_runs(
        experiment_ids=experiment_ids,
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(f"tidak ada run di {tracking_uri}")
    return runs[0].info.run_id


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    args = parser.parse_args(argv)
    print(latest_run_id(args.tracking_uri))


if __name__ == "__main__":
    main()
