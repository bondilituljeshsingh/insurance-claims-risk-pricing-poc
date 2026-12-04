"""ClaimPulse Enterprise Inference Engine & Actuarial Pricing API."""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.config import settings
from src.explain_shap import ExplainabilityEngine
from src.generate_sample_data import generate_claims_dataset
from src.pricing_engine import ActuarialEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("claimpulse-api")

START_TIME = time.time()
MODEL_STORE: dict[str, Any] = {}
AUDIT_LOG_BUFFER: list[dict[str, Any]] = []
LATENCY_SAMPLES_MS: list[float] = []


# ---------------------------------------------------------------------------
# Pydantic v2 Request / Response Schemas
# ---------------------------------------------------------------------------


class ClaimPayload(BaseModel):
    policy_id: str = Field(..., examples=["POL-8492011"])
    customer_age: int = Field(..., ge=18, le=100, examples=[42])
    customer_tenure_months: int = Field(..., ge=0, le=480, examples=[36])
    annual_premium: float = Field(..., ge=100.0, le=25000.0, examples=[1450.00])
    deductible: int = Field(..., ge=0, le=10000, examples=[1000])
    umbrella_limit: int = Field(default=0, ge=0, examples=[1000000])
    auto_make: str = Field(..., examples=["Audi"])
    auto_model: str = Field(..., examples=["A4"])
    auto_year: int = Field(..., ge=1990, le=2026, examples=[2021])
    incident_type: str = Field(..., examples=["Multi-vehicle Collision"])
    collision_type: str = Field(..., examples=["Side Collision"])
    incident_severity: str = Field(..., examples=["Major Damage"])
    authorities_contacted: str = Field(..., examples=["Police"])
    incident_hour_of_the_day: int = Field(..., ge=0, le=23, examples=[2])
    number_of_vehicles_involved: int = Field(..., ge=1, le=10, examples=[2])
    witnesses: int = Field(default=0, ge=0, le=10, examples=[0])
    police_report_available: str = Field(..., examples=["NO"])
    bodily_injuries: int = Field(default=0, ge=0, le=10, examples=[1])
    capital_gains: float = Field(default=0.0, examples=[0.0])
    capital_loss: float = Field(default=0.0, examples=[-12000.0])
    past_claims_count: int = Field(default=0, ge=0, le=20, examples=[2])
    days_to_report: int = Field(default=0, ge=0, le=365, examples=[14])
    insured_occupation: str = Field(default="craft-repair", examples=["craft-repair"])
    reported_claim_amount: float | None = Field(default=None, ge=0.0, examples=[32400.0])

    @field_validator("police_report_available")
    @classmethod
    def validate_police_report(cls, v: str) -> str:
        clean = v.upper().strip()
        if clean not in ("YES", "NO", "PENDING"):
            raise ValueError("police_report_available must be 'YES', 'NO', or 'PENDING'")
        return clean


class ShapDriver(BaseModel):
    feature: str
    attribution: float
    description: str


class TriageScoreResponse(BaseModel):
    claim_id: str
    policy_id: str
    triage_decision: str
    fraud_probability: float
    fraud_risk_tier: str
    predicted_severity_usd: float
    indicated_renewal_premium_usd: float
    renewal_adjustment_pct: float
    top_positive_risk_factors: list[ShapDriver]
    top_negative_risk_factors: list[ShapDriver]
    adjuster_natural_language_brief: str
    latency_ms: float


class BatchScoreResponse(BaseModel):
    batch_size: int
    triage_summary: dict[str, int]
    total_predicted_severity_usd: float
    mean_fraud_probability: float
    records: list[TriageScoreResponse]
    batch_latency_ms: float


class SimulationParams(BaseModel):
    fraud_cutoff: float = Field(default=0.65, ge=0.30, le=0.90)
    auto_approve_cap: float = Field(default=7500.0, ge=1000.0, le=20000.0)
    expense_profit_load: float = Field(default=1.25, ge=1.10, le=1.60)
    auto_approve_fraud_floor: float = Field(default=0.15, ge=0.05, le=0.40)


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    models_loaded: bool
    versions: dict[str, str]
    memory_mb: float
    cpu_threads: int
    latency_p50_ms: float
    latency_p99_ms: float
    total_scored_claims: int
    artifact_hashes: dict[str, str]
    model_benchmarks: dict[str, Any]


# ---------------------------------------------------------------------------
# Artifact Loading & Lifecycle
# ---------------------------------------------------------------------------


def _load_persisted_audit_logs() -> None:
    """Hydrate in-memory audit buffer and latency samples from durable JSONL ledger."""
    AUDIT_LOG_BUFFER.clear()
    LATENCY_SAMPLES_MS.clear()
    log_path = settings.AUDIT_LOG_PATH
    if not log_path.exists():
        return
    try:
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                entry = json.loads(text)
                AUDIT_LOG_BUFFER.append(entry)
                if "latency_ms" in entry:
                    LATENCY_SAMPLES_MS.append(float(entry["latency_ms"]))
        if len(AUDIT_LOG_BUFFER) > 1000:
            del AUDIT_LOG_BUFFER[:-1000]
        if len(LATENCY_SAMPLES_MS) > 2000:
            del LATENCY_SAMPLES_MS[:-2000]
    except (OSError, ValueError) as exc:
        logger.warning("Failed to reload audit ledger (%s); starting fresh buffer.", exc)


def load_artifacts() -> None:
    """Load serialized ML models, preprocessor, actuarial engine, and TreeSHAP explainer."""
    artifacts_dir = settings.ARTIFACTS_DIR
    try:
        preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
        fraud_model = joblib.load(artifacts_dir / "fraud_model.joblib")
        severity_model = joblib.load(artifacts_dir / "severity_model.joblib")
        actuarial = ActuarialEngine(
            baseline_stats_path=artifacts_dir / "baseline_stats.json",
            drift_state_path=settings.DRIFT_STATE_PATH,
        )
        explainer = ExplainabilityEngine(model=fraud_model, preprocessor=preprocessor)

        MODEL_STORE["preprocessor"] = preprocessor
        MODEL_STORE["fraud_model"] = fraud_model
        MODEL_STORE["severity_model"] = severity_model
        MODEL_STORE["actuarial"] = actuarial
        MODEL_STORE["explainer"] = explainer
        _load_persisted_audit_logs()
        logger.info(
            "All ClaimPulse model artifacts loaded (%d persisted audit records).",
            len(AUDIT_LOG_BUFFER),
        )
    except Exception as exc:
        logger.warning("Production artifacts not initialized (%s). Running in standby.", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    description="Production-grade dual-track claims fraud detection, severity estimation, SHAP XAI, and actuarial pricing API.",
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(settings.STATIC_DIR)), name="static")


def _persist_audit_entries(entries: list[dict[str, Any]]) -> None:
    """Append committed audit entries to memory buffer and durable JSONL ledger."""
    if not entries:
        return
    for entry in entries:
        AUDIT_LOG_BUFFER.append(entry)
        LATENCY_SAMPLES_MS.append(float(entry["latency_ms"]))
    if len(AUDIT_LOG_BUFFER) > 1000:
        del AUDIT_LOG_BUFFER[:-1000]
    if len(LATENCY_SAMPLES_MS) > 2000:
        del LATENCY_SAMPLES_MS[:-2000]

    log_path = settings.AUDIT_LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def _build_claim_response(
    payload: ClaimPayload,
    raw_df: pd.DataFrame,
    fraud_prob: float,
    predicted_sev: float,
    req_start: float | None = None,
    fixed_latency_ms: float | None = None,
    include_shap: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    claim_uuid = f"CLM-{uuid.uuid4().hex[:8].upper()}"
    actuarial: ActuarialEngine = MODEL_STORE["actuarial"]

    renewal_premium, tier = actuarial.calculate_renewal(
        base_premium=payload.annual_premium,
        fraud_prob=fraud_prob,
        severity_estimate=predicted_sev,
        tenure_months=payload.customer_tenure_months,
    )
    triage_route = actuarial.resolve_triage(
        fraud_prob=fraud_prob,
        severity=predicted_sev,
        reported_amount=payload.reported_claim_amount,
        incident_type=payload.incident_type,
        witnesses=payload.witnesses,
        police_report_available=payload.police_report_available,
    )
    renewal_diff_pct = round(
        ((renewal_premium - payload.annual_premium) / max(payload.annual_premium, 1.0)) * 100.0,
        2,
    )

    if include_shap:
        explainer: ExplainabilityEngine = MODEL_STORE["explainer"]
        pos_drivers, neg_drivers, brief = explainer.explain_instance(
            raw_df, fraud_prob, triage_route
        )
    else:
        pos_drivers, neg_drivers = [], []
        brief = f"Batch triage assigned {triage_route} (P(Fraud)={fraud_prob:.1%}, Severity=${predicted_sev:,.0f})."

    elapsed_ms = (
        round((time.perf_counter() - req_start) * 1000.0, 2)
        if req_start is not None
        else float(fixed_latency_ms or 0.0)
    )

    audit_entry = {
        "claim_id": claim_uuid,
        "policy_id": payload.policy_id,
        "timestamp": time.time(),
        "triage_decision": triage_route,
        "fraud_probability": round(fraud_prob, 4),
        "predicted_severity": round(predicted_sev, 2),
        "indicated_renewal_premium_usd": round(renewal_premium, 2),
        "model_version": "XGB-Calibrated-v1 / LGBM-Huber-v1",
        "top_driver": pos_drivers[0]["description"] if pos_drivers else brief,
        "latency_ms": elapsed_ms,
    }
    response_payload = {
        "claim_id": claim_uuid,
        "policy_id": payload.policy_id,
        "triage_decision": triage_route,
        "fraud_probability": round(fraud_prob, 4),
        "fraud_risk_tier": tier,
        "predicted_severity_usd": round(predicted_sev, 2),
        "indicated_renewal_premium_usd": round(renewal_premium, 2),
        "renewal_adjustment_pct": renewal_diff_pct,
        "top_positive_risk_factors": pos_drivers,
        "top_negative_risk_factors": neg_drivers,
        "adjuster_natural_language_brief": brief,
        "latency_ms": elapsed_ms,
    }
    return response_payload, audit_entry


# ---------------------------------------------------------------------------
# Core REST Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def serve_command_center() -> HTMLResponse:
    index_file = settings.STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse(
            "ClaimPulse System Operational. static/index.html not found.",
            status_code=200,
        )
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
async def healthcheck() -> dict[str, Any]:
    loaded = "fraud_model" in MODEL_STORE and "severity_model" in MODEL_STORE
    proc = psutil.Process(os.getpid())
    mem_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    p50 = round(float(np.percentile(LATENCY_SAMPLES_MS, 50)), 2) if LATENCY_SAMPLES_MS else 0.0
    p99 = round(float(np.percentile(LATENCY_SAMPLES_MS, 99)), 2) if LATENCY_SAMPLES_MS else 0.0

    meta = (
        MODEL_STORE["actuarial"].baseline_stats.get("metadata", {})
        if "actuarial" in MODEL_STORE
        else {}
    )

    return {
        "status": "healthy" if loaded else "degraded",
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "models_loaded": loaded,
        "versions": {
            "fraud_classifier": "XGBoost-Calibrated-Isotonic",
            "severity_regressor": "LightGBM-Huber-LogTarget",
            "feature_pipeline": "Sklearn-ColumnTransformer-DomainV1",
        },
        "memory_mb": mem_mb,
        "cpu_threads": proc.num_threads(),
        "latency_p50_ms": p50,
        "latency_p99_ms": p99,
        "total_scored_claims": len(AUDIT_LOG_BUFFER),
        "artifact_hashes": meta.get("artifact_hashes", {}),
        "model_benchmarks": {
            "fraud": meta.get("fraud_benchmarks", []),
            "severity": meta.get("severity_benchmarks", []),
            "cv_pr_auc_mean": meta.get("fraud_cv_pr_auc_mean"),
            "cv_pr_auc_std": meta.get("fraud_cv_pr_auc_std"),
        },
    }


@app.post("/score-claim", response_model=TriageScoreResponse)
async def score_claim(payload: ClaimPayload, audit: bool = True) -> dict[str, Any]:
    req_start = time.perf_counter()
    if "fraud_model" not in MODEL_STORE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference models not yet loaded into memory.",
        )

    raw_df = pd.DataFrame([payload.model_dump()])
    try:
        X_trans = MODEL_STORE["preprocessor"].transform(raw_df)
        fraud_prob = float(MODEL_STORE["fraud_model"].predict_proba(X_trans)[0, 1])
        predicted_sev = float(np.expm1(MODEL_STORE["severity_model"].predict(X_trans)[0]))
        predicted_sev = float(np.clip(predicted_sev, 250.0, 150000.0))
    except Exception as err:
        logger.error("Inference execution failure: %s", err)
        raise HTTPException(
            status_code=500, detail=f"Prediction transformation error: {err}"
        ) from err

    if audit:
        MODEL_STORE["actuarial"].record_observation(raw_df)
    result, audit_entry = _build_claim_response(
        payload=payload,
        raw_df=raw_df,
        fraud_prob=fraud_prob,
        predicted_sev=predicted_sev,
        req_start=req_start,
        include_shap=True,
    )
    if audit:
        _persist_audit_entries([audit_entry])
    return result


@app.post("/score-batch", response_model=BatchScoreResponse)
async def score_batch(claims: list[ClaimPayload]) -> dict[str, Any]:
    if not claims:
        raise HTTPException(status_code=400, detail="Empty claim batch submitted.")
    if "fraud_model" not in MODEL_STORE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference models not yet loaded into memory.",
        )

    batch_start = time.perf_counter()
    raw_df = pd.DataFrame([c.model_dump() for c in claims])

    try:
        X_trans = MODEL_STORE["preprocessor"].transform(raw_df)
        fraud_probs = MODEL_STORE["fraud_model"].predict_proba(X_trans)[:, 1]
        sev_preds = np.clip(
            np.expm1(MODEL_STORE["severity_model"].predict(X_trans)),
            250.0,
            150000.0,
        )
    except Exception as err:
        logger.error("Batch inference failure: %s", err)
        raise HTTPException(status_code=500, detail=f"Batch inference error: {err}") from err

    MODEL_STORE["actuarial"].record_observation(raw_df)
    per_item_ms = round(((time.perf_counter() - batch_start) * 1000.0) / len(claims), 2)

    records: list[dict[str, Any]] = []
    audit_entries: list[dict[str, Any]] = []
    triage_counts = {
        "AUTO_APPROVE": 0,
        "STANDARD_REVIEW": 0,
        "SIU_FRAUD_INVESTIGATION": 0,
    }
    for i, claim in enumerate(claims):
        row_df = raw_df.iloc[[i]]
        fp = float(fraud_probs[i])
        sev = float(sev_preds[i])
        include_shap = len(claims) <= 30 or fp >= 0.60
        res, audit_entry = _build_claim_response(
            payload=claim,
            raw_df=row_df,
            fraud_prob=fp,
            predicted_sev=sev,
            fixed_latency_ms=per_item_ms,
            include_shap=include_shap,
        )
        triage_counts[res["triage_decision"]] = triage_counts.get(res["triage_decision"], 0) + 1
        records.append(res)
        audit_entries.append(audit_entry)

    _persist_audit_entries(audit_entries)
    batch_ms = round((time.perf_counter() - batch_start) * 1000.0, 2)
    return {
        "batch_size": len(records),
        "triage_summary": triage_counts,
        "total_predicted_severity_usd": round(float(np.sum(sev_preds)), 2),
        "mean_fraud_probability": round(float(np.mean(fraud_probs)), 4),
        "records": records,
        "batch_latency_ms": batch_ms,
    }


@app.post("/simulate-policy")
async def simulate_policy(params: SimulationParams) -> dict[str, Any]:
    if "actuarial" not in MODEL_STORE:
        raise HTTPException(status_code=503, detail="Actuarial engine unavailable.")

    actuarial: ActuarialEngine = MODEL_STORE["actuarial"]
    cohort_rows = actuarial.baseline_stats.get("simulation_cohort", [])
    cohort_df = pd.DataFrame(cohort_rows) if cohort_rows else None

    return actuarial.simulate_policy_cohort(
        fraud_cutoff=params.fraud_cutoff,
        auto_approve_cap=params.auto_approve_cap,
        expense_profit_load=params.expense_profit_load,
        auto_approve_fraud_floor=params.auto_approve_fraud_floor,
        cohort_df=cohort_df,
    )


@app.get("/drift-status")
async def get_drift_status() -> dict[str, Any]:
    if "actuarial" not in MODEL_STORE:
        raise HTTPException(status_code=503, detail="Actuarial drift engine unavailable.")
    return MODEL_STORE["actuarial"].compute_population_drift()


@app.post("/drift-reset")
async def reset_drift_buffer() -> dict[str, str]:
    if "actuarial" not in MODEL_STORE:
        raise HTTPException(status_code=503, detail="Actuarial drift engine unavailable.")
    MODEL_STORE["actuarial"].reset_observations()
    return {"status": "reset", "message": "Live PSI observation window cleared."}


@app.get("/sample-batch")
async def get_sample_batch(count: int = 500, drift: bool = False) -> list[dict[str, Any]]:
    """Generate synthetic validation claims (optionally shifted to demonstrate PSI alerts)."""
    n = max(1, min(count, 1000))
    seed = int(time.time()) % 100000 if drift else settings.RANDOM_SEED + 7
    df = generate_claims_dataset(n_records=n, seed=seed)
    if drift:
        # Simulate severe covariate shift (younger high-risk cohort, delayed reporting, inflated amounts)
        df["customer_age"] = np.clip(df["customer_age"] - 14, 18, 85)
        df["days_to_report"] = np.clip(df["days_to_report"] + 18, 0, 45)
        df["reported_claim_amount"] = (df["reported_claim_amount"] * 1.95).round(2)
        df["past_claims_count"] = np.clip(df["past_claims_count"] + 2, 0, 8)
    df = df.drop(columns=["fraud_reported", "total_claim_amount"], errors="ignore")
    return df.to_dict(orient="records")


@app.get("/logs")
async def fetch_logs(limit: int = 50) -> list[dict[str, Any]]:
    n = max(1, min(limit, 500))
    return list(reversed(AUDIT_LOG_BUFFER[-n:]))
