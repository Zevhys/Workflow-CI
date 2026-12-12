# .workflow

Workflow CI yang sebenarnya ada di `.github/workflows/ci.yml` (GitHub Actions hanya membaca folder itu).
Folder ini hanya penjelas untuk struktur submission Dicoding.

Alur `ci.yml`: latih model (`mlflow run MLProject`) → simpan artefak ke `artifacts/<run_id>/`
→ `mlflow models build-docker` → push image ke Docker Hub.
Kredensial Docker Hub hanya dari GitHub Secrets `DOCKERHUB_USERNAME` dan `DOCKERHUB_TOKEN`.
