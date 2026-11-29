# G156 · MP265 · PG Room Rent Prediction (Surat)

End-to-end MLOps pipeline for estimating monthly PG room rent in Surat (`SCSE3040 – MLOps`).

## Team Members
| Enrollment Number | Name |
| --- | --- |
| S24CSEU2686 | Shubhangi Singh |
| S24CSEU2497 | Mukul Dabas |
| S24CSEU1056 | Neil David |
| S24CSEU2477 | Ashutosh Gupta Kumar |

## Repository Structure
| Path | Purpose |
| --- | --- |
| `data/raw/` & `data/processed/` | DVC-tracked raw datasets and cleaned training data |
| `src/mp265/` | Diagnostics, cleaning, training, registry, monitoring, retraining, prediction, and API |
| `app/` | FastAPI application entrypoint |
| `tests/` | Automated `pytest` suite for data cleaning and FastAPI endpoints |
| `models/` | Exported champion model artifact (`model.joblib`) |
| `predictions/` | Final holdout predictions (`holdout_predictions.csv`) |
| `reports/findings.yaml` | Audited data issues, MLflow tracking IDs, and monitoring results |
| `k8s/` | Kubernetes Deployment and Service manifests |
| `.github/workflows/ci.yml` | GitHub Actions CI pipeline |
| `params.yaml` | Dataset and output artifact paths |

## Quickstart

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"

python -m mp265.diagnostics
python -m mp265.cleaning
python -m mp265.training
python -m mp265.register_model
python -m mp265.monitoring
python -m mp265.retrain
python -m mp265.predict

pytest -v
uvicorn app.main:app --reload --port 8000