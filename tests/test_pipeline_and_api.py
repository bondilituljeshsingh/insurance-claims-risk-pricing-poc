"""End-to-end unit and integration tests for ClaimPulse ML pipeline, pricing, and FastAPI."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import MODEL_STORE, app, load_artifacts
from src.config import settings
from src.data_pipeline import DomainFeatureEngineer, build_preprocessor
from src.generate_sample_data import generate_claims_dataset
from src.pricing_engine import ActuarialEngine


def _routine_claim_payload() -> dict:
    return {
        "policy_id": "POL-1002341",
        "customer_age": 48,
        "customer_tenure_months": 120,
        "annual_premium": 1150.0,
        "deductible": 1000,
        "umbrella_limit": 0,
        "auto_make": "Toyota",
        "auto_model": "Camry",
        "auto_year": 2020,
        "incident_type": "Parked Car",
        "collision_type": "Rear Collision",
        "incident_severity": "Trivial Damage",
        "authorities_contacted": "Police",
        "incident_hour_of_the_day": 14,
        "number_of_vehicles_involved": 1,
        "witnesses": 2,
        "police_report_available": "YES",
        "bodily_injuries": 0,
        "capital_gains": 15000.0,
        "capital_loss": 0.0,
        "past_claims_count": 0,
        "days_to_report": 1,
        "insured_occupation": "exec-managerial",
        "reported_claim_amount": 1350.0,
    }


def _siu_fraud_payload() -> dict:
    return {
        "policy_id": "POL-9948210",
        "customer_age": 26,
        "customer_tenure_months": 2,
        "annual_premium": 980.0,
        "deductible": 500,
        "umbrella_limit": 1000000,
        "auto_make": "BMW",
        "auto_model": "3 Series",
        "auto_year": 2014,
        "incident_type": "Single-vehicle Collision",
        "collision_type": "Front Collision",
        "incident_severity": "Total Loss",
        "authorities_contacted": "None",
        "incident_hour_of_the_day": 2,
        "number_of_vehicles_involved": 1,
        "witnesses": 0,
        "police_report_available": "NO",
        "bodily_injuries": 2,
        "capital_gains": 0.0,
        "capital_loss": -45000.0,
        "past_claims_count": 4,
        "days_to_report": 29,
        "insured_occupation": "sales",
        "reported_claim_amount": 48500.0,
    }


def test_synthetic_data_schema_and_ranges():
    df = generate_claims_dataset(n_records=400, seed=42)
    assert len(df) == 400
    assert "fraud_reported" in df.columns
    assert "total_claim_amount" in df.columns
    assert set(df["fraud_reported"].unique()).issubset({0, 1})
    assert df["total_claim_amount"].min() >= 250.0
    assert df["total_claim_amount"].max() <= 125000.0
    assert df["policy_id"].str.match(r"^POL-\d{7}$").all()


def test_domain_feature_engineer_and_leakage_stripping():
    df = generate_claims_dataset(n_records=50, seed=7)
    df["adjuster_notes"] = "sensitive post-hoc note"
    df_with_none = df.copy()
    df_with_none.loc[0, "reported_claim_amount"] = np.nan

    engineer = DomainFeatureEngineer()
    transformed = engineer.transform(df_with_none)

    assert "policy_id" not in transformed.columns
    assert "fraud_reported" not in transformed.columns
    assert "total_claim_amount" not in transformed.columns
    assert "adjuster_notes" not in transformed.columns
    assert "claim_to_asset_value_ratio" in transformed.columns
    assert "witness_police_consistency_score" in transformed.columns
    assert not transformed["intake_claim_estimate"].isna().any()

    prep = build_preprocessor()
    X_mat = prep.fit_transform(df.drop(columns=["fraud_reported", "total_claim_amount"]), df["fraud_reported"])
    assert X_mat.shape[0] == 50
    assert not np.isnan(X_mat).any()


def test_actuarial_pricing_and_triage_rules():
    engine = ActuarialEngine()
    assert engine.resolve_triage(fraud_prob=0.05, severity=2200.0) == "AUTO_APPROVE"
    assert engine.resolve_triage(fraud_prob=0.30, severity=18000.0) == "STANDARD_REVIEW"
    assert engine.resolve_triage(fraud_prob=0.78, severity=15000.0) == "SIU_FRAUD_INVESTIGATION"
    assert (
        engine.resolve_triage(
            fraud_prob=0.40,
            severity=60000.0,
            incident_type="Single-vehicle Collision",
            witnesses=0,
            police_report_available="NO",
        )
        == "SIU_FRAUD_INVESTIGATION"
    )

    prem_low, tier_low = engine.calculate_renewal(1200.0, fraud_prob=0.04, severity_estimate=1800.0, tenure_months=120)
    prem_high, tier_high = engine.calculate_renewal(1200.0, fraud_prob=0.82, severity_estimate=35000.0, tenure_months=12)
    assert tier_low == "Preferred Tier"
    assert tier_high == "Severe Exposure Surcharge"
    assert prem_high > prem_low


def test_psi_drift_computation():
    rng = np.random.default_rng(42)
    baseline = rng.normal(40, 10, size=2000)
    edges = np.quantile(baseline, np.linspace(0, 1, 11))
    counts, _ = np.histogram(baseline, bins=edges)
    props = (counts / len(baseline)).tolist()

    stable_psi = ActuarialEngine.compute_psi_from_bins(props, edges.tolist(), rng.normal(40, 10, size=500))
    shifted_psi = ActuarialEngine.compute_psi_from_bins(props, edges.tolist(), rng.normal(62, 12, size=500))

    assert stable_psi < 0.10
    assert shifted_psi >= 0.25


@pytest.mark.skipif(
    not settings.FRAUD_MODEL_PATH.exists(),
    reason="Trained model artifacts not present yet.",
)
def test_fastapi_endpoints_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "AUDIT_LOG_PATH", tmp_path / "audit_ledger.jsonl")
    monkeypatch.setattr(settings, "DRIFT_STATE_PATH", tmp_path / "live_drift_state.json")
    load_artifacts()
    assert "fraud_model" in MODEL_STORE

    with TestClient(app) as client:
        # 1. Health & UI
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "ClaimPulse" in r_ui.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "healthy"
        assert health["models_loaded"] is True

        # 2. Routine Claim Scoring
        r_routine = client.post("/score-claim", json=_routine_claim_payload())
        assert r_routine.status_code == 200
        routine = r_routine.json()
        assert routine["triage_decision"] == "AUTO_APPROVE"
        assert routine["fraud_probability"] < 0.25
        assert len(routine["adjuster_natural_language_brief"]) > 20

        # 3. SIU Fraud Claim Scoring
        r_fraud = client.post("/score-claim", json=_siu_fraud_payload())
        assert r_fraud.status_code == 200
        fraud = r_fraud.json()
        assert fraud["triage_decision"] == "SIU_FRAUD_INVESTIGATION"
        assert fraud["fraud_probability"] >= 0.65
        assert len(fraud["top_positive_risk_factors"]) >= 1

        # 4. Validation Guard
        bad_payload = _routine_claim_payload()
        bad_payload["police_report_available"] = "INVALID"
        r_bad = client.post("/score-claim", json=bad_payload)
        assert r_bad.status_code == 422

        # 5. Batch Scoring
        r_batch = client.post("/score-batch", json=[_routine_claim_payload(), _siu_fraud_payload()])
        assert r_batch.status_code == 200
        batch = r_batch.json()
        assert batch["batch_size"] == 2
        assert len(batch["records"]) == 2

        # 6. What-If Policy Simulation
        r_sim = client.post(
            "/simulate-policy",
            json={"fraud_cutoff": 0.65, "auto_approve_cap": 7500.0, "expense_profit_load": 1.25},
        )
        assert r_sim.status_code == 200
        sim = r_sim.json()
        assert 0.0 <= sim["auto_approval_rate_pct"] <= 100.0
        assert sim["estimated_annual_lae_savings_usd"] >= 0.0

        # 7. Drift Status & Audit Logs
        r_drift = client.get("/drift-status")
        assert r_drift.status_code == 200
        assert "overall_status" in r_drift.json()

        r_logs = client.get("/logs?limit=10")
        assert r_logs.status_code == 200
        assert len(r_logs.json()) >= 2

        # 8. Preview mode (audit=false) should NOT increment audit count
        count_before = client.get("/health").json()["total_scored_claims"]
        r_preview = client.post("/score-claim?audit=false", json=_routine_claim_payload())
        assert r_preview.status_code == 200
        count_after = client.get("/health").json()["total_scored_claims"]
        assert count_after == count_before

        # 9. Audit logs & drift state persist across reload
        assert settings.AUDIT_LOG_PATH.exists()
        assert settings.DRIFT_STATE_PATH.exists()
        load_artifacts()
        assert len(client.get("/logs?limit=50").json()) == count_after
