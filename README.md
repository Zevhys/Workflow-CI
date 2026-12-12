# Workflow-CI

Pipeline CI untuk model prediksi churn pelanggan telekomunikasi (Telco Customer Churn).

- `MLProject/` — proyek MLflow (`MLProject`, `conda.yaml`, `modelling.py`, dataset hasil preprocessing).
- `.github/workflows/ci.yml` — melatih ulang model, menyimpan artefak ke `artifacts/<run_id>/`, membangun image Docker dengan `mlflow models build-docker`, dan mendorongnya ke Docker Hub.
- Tautan image Docker Hub ada di `MLProject/DockerHub.txt`.

Jalankan lokal:

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI="file:$PWD/mlruns"
mlflow run MLProject --env-manager local
python -m pytest MLProject/tests -q
```
