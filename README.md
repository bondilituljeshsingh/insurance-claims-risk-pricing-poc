# ClaimPulse: Enterprise Claims Intelligence & Dynamic Pricing

ClaimPulse is an end-to-end Property & Casualty (P&C) insurance intelligence microservice and interactive operational Command Center. It combines dual-signal machine learning (calibrated XGBoost fraud classification + LightGBM Huber severity regression), exact TreeSHAP explainability, Bühlmann credibility dynamic renewal pricing, automated triage routing, and Population Stability Index (PSI) drift monitoring.

## Architecture

```
[ Raw Claims Batch / FNOL Stream ]
               │
               ▼
   [ 1. Ingestion & Validation ] ──► Pydantic v2 Schema Enforcement & Type Sanitization
               │
               ▼
   [ 2. Feature Pipeline ]       ──► Leakage-Free ColumnTransformer + Domain Features
               │
               ▼
   [ 3. Dual-Track ML Engine ]   ──► XGBoost (Fraud Probability) + LightGBM (Severity USD)
               │
               ▼
   [ 4. XAI & Actuarial Engine ] ──► Fast TreeSHAP Attributions & Credibility Renewal Formula
               │
               ▼
   [ 5. Decision Arbitration ]   ──► AUTO_APPROVE | STANDARD_REVIEW | SIU_FRAUD_INVESTIGATION
               │
               ▼
   [ 6. Telemetry & Storage ]    ──► PSI Drift Detection, MLflow Tracking, Audit Stream
               │
               ▼
   [ 7. Command Center UI ]      ──► 4-Workspace Dark FinTech Console (static/index.html)
```

## Quickstart (Local Python 3.11 / 3.12)

### 1. Environment & Dependencies
```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Generate Synthetic Claims Dataset (25,000 Records)
```bash
python -m src.generate_sample_data --records 25000 --output data/raw/claims_historical.csv
```

### 3. Train Models, Log to MLflow & Package Artifacts
```bash
python -m src.train_models --data-path data/raw/claims_historical.csv --mlflow-tracking-uri ./mlruns
```
Serialized artifacts created in `artifacts/`:
- `artifacts/preprocessor.joblib`
- `artifacts/fraud_model.joblib`
- `artifacts/severity_model.joblib`
- `artifacts/baseline_stats.json`

### 4. Run Test Suite & Linter
```bash
ruff check src/ tests/
pytest tests/ -v --durations=5
```

### 5. Launch FastAPI & Command Center UI
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
- **Command Center UI:** `http://localhost:8000/`
- **Interactive OpenAPI Docs:** `http://localhost:8000/docs`

## Docker Deployment

```bash
docker build -t claimpulse:latest .
docker run -d --name claimpulse-prod -p 8000:8000 claimpulse:latest
```
Or with `docker-compose`:
```bash
docker compose up --build
```

## REST API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the ClaimPulse Command Center SPA |
| `GET` | `/health` | Readiness check, memory/latency telemetry, model benchmarks |
| `POST` | `/score-claim` | Real-time dual scoring, TreeSHAP drivers, renewal pricing & triage |
| `POST` | `/score-batch` | High-throughput batch portfolio scoring and drift tracking |
| `POST` | `/simulate-policy` | What-if simulation across fraud & indemnity thresholds |
| `GET` | `/drift-status` | Live PSI and Z-score drift diagnostics vs. training baseline |
| `GET` | `/logs` | Chronological audit stream of recent claim adjudications |
