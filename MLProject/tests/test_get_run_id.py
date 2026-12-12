"""Tes memakai MlflowClient langsung (tanpa status global fluent) agar tidak mencemari tes lain."""
import time

import pytest
from mlflow.tracking import MlflowClient

from get_run_id import latest_run_id


def test_latest_run_id_returns_most_recent(tmp_path):
    uri = f"file:{tmp_path}/mlruns"
    client = MlflowClient(uri)
    exp = client.create_experiment("e")
    client.create_run(exp)
    time.sleep(0.05)
    second = client.create_run(exp)
    assert latest_run_id(uri) == second.info.run_id


def test_latest_run_id_spans_all_experiments(tmp_path):
    uri = f"file:{tmp_path}/mlruns"
    client = MlflowClient(uri)
    client.create_run(client.create_experiment("a"))
    time.sleep(0.05)
    newest = client.create_run(client.create_experiment("b"))
    assert latest_run_id(uri) == newest.info.run_id


def test_latest_run_id_without_runs_raises(tmp_path):
    with pytest.raises(RuntimeError, match="tidak ada run"):
        latest_run_id(f"file:{tmp_path}/kosong")
