import pytest
from mlflow.tracking import MlflowClient

from store_artifacts import store_artifacts


def _run_with_artifacts(tmp_path, big_bytes=0):
    uri = f"file:{tmp_path}/mlruns"
    client = MlflowClient(uri)
    run = client.create_run(client.create_experiment("e"))
    src = tmp_path / "src"
    (src / "model").mkdir(parents=True)
    (src / "model" / "MLmodel").write_text("flavors: {}")
    (src / "metric_info.json").write_text("{}")
    if big_bytes:
        (src / "model" / "model.pkl").write_bytes(b"0" * big_bytes)
    client.log_artifacts(run.info.run_id, str(src))
    return uri, run.info.run_id


def test_store_artifacts_copies_tree_under_run_id(tmp_path):
    uri, run_id = _run_with_artifacts(tmp_path)
    dest = store_artifacts(uri, run_id, tmp_path / "out")
    assert dest == tmp_path / "out" / run_id
    assert (dest / "model" / "MLmodel").read_text() == "flavors: {}"
    assert (dest / "metric_info.json").exists()


def test_store_artifacts_rejects_oversized_file_and_leaves_nothing(tmp_path):
    uri, run_id = _run_with_artifacts(tmp_path, big_bytes=2 * 1024 * 1024)
    with pytest.raises(RuntimeError, match=r"1 MB.*model\.pkl"):
        store_artifacts(uri, run_id, tmp_path / "out", max_mb=1)
    assert not (tmp_path / "out" / run_id).exists()
