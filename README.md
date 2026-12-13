# ModelGuard | MLOps & Model Risk Management

[![CI](https://github.com/Datamathican/modelguard-mlops-risk-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Datamathican/modelguard-mlops-risk-platform/actions/workflows/ci.yml)

Educational AI-assisted model lifecycle exercise using independent synthetic credit cohorts. No employer data, production deployment or regulatory compliance claim.

```mermaid
flowchart LR
 A[Synthetic cohorts] --> B[Train champion and challenger] --> C[Validation gate] --> D[Pending human review]
 B --> E[MLflow registry]
 B --> F[Held-out drift and performance]
 B --> G[Local champion API]
```

## Reproduce
Python 3.11+; run from repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python modelguard.py
uvicorn api:app --host 127.0.0.1
```

Open http://127.0.0.1:8000/docs to test the local API. For optional MLflow tracking and version registration:

```bash
pip install -r requirements-mlflow.txt
python modelguard.py --mlflow
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
```

Docker (local only): `docker build -t modelguard .` then `docker run --rm -p 127.0.0.1:8000:8000 modelguard`.

## Actual baseline results
4,000 training, 1,500 validation, 1,500 shifted holdout observations. Champion validation AUC 0.7136, challenger 0.7083; gate rejected challenger. Held-out champion AUC 0.6963, Brier 0.2040. Utilisation PSI 1.8106 triggered a drift alert. See reports/metrics.json. Four local tests passed, including API validation and missing model handling. MLflow installation was unavailable in the build environment; registry integration and Docker build are implemented but unverified. CI attempts both. Dependency ranges are not a lockfile.

The API serves the original champion, not a candidate. The gate is an illustrative recommendation, not approval. No authenticated approval system or automated deployment exists. Synthetic results do not establish real credit model suitability.

[Architecture and limitations](docs/architecture.md) | [Interview guide](INTERVIEW_GUIDE.md)
