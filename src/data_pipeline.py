"""Leakage-free feature engineering and scikit-learn preprocessing pipeline."""


import numpy as np
import pandas as pd
from category_encoders import TargetEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import estimate_vehicle_market_value

POST_INVESTIGATION_COLUMNS: list[str] = [
    "policy_id",
    "fraud_reported",
    "total_claim_amount",
    "adjuster_notes",
    "salvage_recovery",
    "litigation_tag",
    "post_hoc_fraud_flag",
]

RAW_NUMERIC_FEATURES: list[str] = [
    "customer_age",
    "customer_tenure_months",
    "annual_premium",
    "deductible",
    "umbrella_limit",
    "auto_year",
    "incident_hour_of_the_day",
    "number_of_vehicles_involved",
    "witnesses",
    "bodily_injuries",
    "capital_gains",
    "capital_loss",
    "past_claims_count",
    "days_to_report",
]

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "estimated_asset_value",
    "intake_claim_estimate",
    "claim_to_premium_ratio",
    "claim_to_asset_value_ratio",
    "policy_tenure_days",
    "days_to_report_delay",
    "prior_claims_velocity",
    "incident_hour_sin",
    "incident_hour_cos",
    "witness_police_consistency_score",
    "deductible_to_premium_ratio",
    "net_capital_position",
]

ALL_NUMERIC_FEATURES: list[str] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

LOW_CARD_CATEGORICAL_FEATURES: list[str] = [
    "auto_make",
    "incident_type",
    "collision_type",
    "incident_severity",
    "authorities_contacted",
    "police_report_available",
]

HIGH_CARD_CATEGORICAL_FEATURES: list[str] = [
    "auto_model",
    "insured_occupation",
]

REQUIRED_INPUT_COLUMNS: list[str] = (
    RAW_NUMERIC_FEATURES
    + LOW_CARD_CATEGORICAL_FEATURES
    + HIGH_CARD_CATEGORICAL_FEATURES
)

_SEVERITY_PROXY_USD = {
    "Trivial Damage": 1400.0,
    "Minor Damage": 4500.0,
    "Major Damage": 20000.0,
    "Total Loss": 32000.0,
}


def _compute_witness_police_score(witnesses: int, police_status: str) -> float:
    status = str(police_status or "").upper().strip()
    w = int(witnesses) if pd.notna(witnesses) else 0
    if w > 0 and status == "YES":
        return 1.0
    if w == 0 and status == "NO":
        return 0.0
    if w > 0 and status == "PENDING":
        return 0.6
    if w == 0 and status == "YES":
        return 0.5
    if w > 0 and status == "NO":
        return 0.4
    return 0.3


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-level domain feature engineering with strict leakage stripping."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Strip identifiers and any post-investigation attributes
        drop_cols = [c for c in POST_INVESTIGATION_COLUMNS if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        # Normalize string columns safely
        if "police_report_available" in df.columns:
            df["police_report_available"] = (
                df["police_report_available"].fillna("NO").astype(str).str.upper().str.strip()
            )

        # Estimate clean vehicle market value
        df["estimated_asset_value"] = [
            estimate_vehicle_market_value(str(make), int(year) if pd.notna(year) else 2018)
            for make, year in zip(
                df.get("auto_make", pd.Series(["Toyota"] * len(df))),
                df.get("auto_year", pd.Series([2018] * len(df))),
                strict=True,
            )
        ]

        # Resolve FNOL intake claim estimate cleanly when reported_claim_amount is absent
        proxy_amounts = np.array(
            [
                _SEVERITY_PROXY_USD.get(str(sev), 6000.0)
                if str(sev) != "Total Loss"
                else 0.85 * val
                for sev, val in zip(df["incident_severity"], df["estimated_asset_value"], strict=True)
            ],
            dtype=float,
        )
        proxy_amounts += df["bodily_injuries"].fillna(0).to_numpy(dtype=float) * 5500.0
        proxy_amounts += (df["number_of_vehicles_involved"].fillna(1).to_numpy(dtype=float) - 1.0) * 3200.0
        proxy_amounts = np.maximum(250.0, proxy_amounts - 0.5 * df["deductible"].fillna(1000).to_numpy(dtype=float))

        if "reported_claim_amount" in df.columns:
            reported = pd.to_numeric(df["reported_claim_amount"], errors="coerce").to_numpy(dtype=float)
            intake = np.where(np.isnan(reported) | (reported <= 0), proxy_amounts, reported)
        else:
            intake = proxy_amounts

        df["intake_claim_estimate"] = intake

        annual_prem = pd.to_numeric(df["annual_premium"], errors="coerce").fillna(1200.0).to_numpy(dtype=float)
        tenure_months = pd.to_numeric(df["customer_tenure_months"], errors="coerce").fillna(12.0).to_numpy(dtype=float)
        past_claims = pd.to_numeric(df["past_claims_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        hours = pd.to_numeric(df["incident_hour_of_the_day"], errors="coerce").fillna(12.0).to_numpy(dtype=float)
        days_delay = pd.to_numeric(df["days_to_report"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        deductible = pd.to_numeric(df["deductible"], errors="coerce").fillna(1000.0).to_numpy(dtype=float)
        cap_gains = pd.to_numeric(df["capital_gains"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        cap_loss = pd.to_numeric(df["capital_loss"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        df["claim_to_premium_ratio"] = intake / (annual_prem + 1.0)
        df["claim_to_asset_value_ratio"] = intake / (df["estimated_asset_value"].to_numpy(dtype=float) + 1.0)
        df["policy_tenure_days"] = tenure_months * 30.4375
        df["days_to_report_delay"] = days_delay
        df["prior_claims_velocity"] = past_claims / (tenure_months / 12.0 + 1.0)
        df["incident_hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        df["incident_hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        df["witness_police_consistency_score"] = [
            _compute_witness_police_score(w, p)
            for w, p in zip(df["witnesses"], df["police_report_available"], strict=True)
        ]
        df["deductible_to_premium_ratio"] = deductible / (annual_prem + 1.0)
        df["net_capital_position"] = cap_gains + cap_loss

        ordered_cols = ALL_NUMERIC_FEATURES + LOW_CARD_CATEGORICAL_FEATURES + HIGH_CARD_CATEGORICAL_FEATURES
        return df[ordered_cols]


def build_preprocessor() -> Pipeline:
    """Construct the end-to-end leakage-free feature engineering and encoding pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    low_card_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    high_card_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("target_enc", TargetEncoder(smoothing=15.0, min_samples_leaf=20)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_FEATURES),
            ("low_cat", low_card_transformer, LOW_CARD_CATEGORICAL_FEATURES),
            ("high_cat", high_card_transformer, HIGH_CARD_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("domain_features", DomainFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract clean, human-legible feature names from a fitted preprocessor."""
    ct: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    raw_names = list(ct.get_feature_names_out())
    cleaned: list[str] = []
    for name in raw_names:
        for prefix in ("num__", "low_cat__", "high_cat__"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        cleaned.append(name)
    return cleaned
