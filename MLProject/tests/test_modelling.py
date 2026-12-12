from mlflow.tracking import MlflowClient

import modelling

DATA = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "telco_churn_preprocessing")


def test_train_logs_params_autolog_metrics_and_model(tmp_path, monkeypatch):
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    run_id = modelling.main(["--data_dir", DATA, "--n_estimators", "7", "--max_depth", "3"])
    client = MlflowClient(uri)
    run = client.get_run(run_id)
    assert run.data.params["n_estimators"] == "7"
    assert run.data.params["max_depth"] == "3"
    assert "training_accuracy_score" in run.data.metrics
    assert "model" in [a.path for a in client.list_artifacts(run_id)]
    assert len(client.search_runs([run.info.experiment_id])) == 1


def test_train_joins_run_created_by_mlflow_run(tmp_path, monkeypatch):
    """`mlflow run` membuat run lebih dulu dan mengoper MLFLOW_RUN_ID: skrip tidak boleh membuat run kedua."""
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    client = MlflowClient(uri)
    parent = client.create_run(client.create_experiment("dari-mlflow-run"))
    monkeypatch.setenv("MLFLOW_RUN_ID", parent.info.run_id)
    run_id = modelling.main(["--data_dir", DATA, "--n_estimators", "3", "--max_depth", "2"])
    assert run_id == parent.info.run_id
    assert len(client.search_runs([parent.info.experiment_id])) == 1
