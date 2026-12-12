"""Salin artefak sebuah run MLflow ke `artifacts/<run_id>/` untuk di-commit ke repositori.

GitHub menolak berkas >100 MB, jadi berkas >95 MB ditolak lebih awal dengan pesan jelas,
sebelum ada yang di-commit.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from mlflow.tracking import MlflowClient

MAX_MB = 95


def store_artifacts(tracking_uri: str, run_id: str, dest_root: Path, max_mb: int = MAX_MB) -> Path:
    dest = Path(dest_root) / run_id
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(MlflowClient(tracking_uri).download_artifacts(run_id, "", tmp))
        too_big = [p for p in local.rglob("*") if p.is_file() and p.stat().st_size > max_mb * 1024 * 1024]
        if too_big:
            names = ", ".join(str(p.relative_to(local)) for p in too_big)
            raise RuntimeError(f"berkas melebihi batas {max_mb} MB dan tidak akan di-commit: {names}")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(local, dest)
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dest", default="artifacts")
    args = parser.parse_args(argv)
    print(store_artifacts(args.tracking_uri, args.run_id, Path(args.dest)))


if __name__ == "__main__":
    main()
