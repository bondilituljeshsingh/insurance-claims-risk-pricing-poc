"""Model training, benchmarking, MLflow experiment tracking, and artifact serialization."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier, XGBRegressor

from src.config import settings
from src.data_pipeline import DomainFeatureEngineer, build_preprocessor


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _build_baseline_stats(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_fraud_train: pd.Series,
    test_fraud_probs: np.ndarray,
    test_severities: np.ndarray,
    fraud_benchmarks: list[dict[str, Any]],
    severity_benchmarks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute reference feature distributions (PSI bins) and out-of-sample simulation cohort."""
    eng_train = DomainFeatureEngineer().transform(X_train)
    monitored_cols = [
        "customer_age",
        "annual_premium",
        "claim_to_premium_ratio",
        "claim_to_asset_value_ratio",
        "days_to_report",
        "prior_claims_velocity",
        "witness_police_consistency_score",
        "estimated_asset_value",
    ]

    monitored_stats: dict[str, Any] = {}
    for col in monitored_cols:
        vals = pd.to_numeric(eng_train[col], errors="coerce").dropna().to_numpy(dtype=float)
        quantiles = np.linspace(0.0, 1.0, 11)
        edges = np.quantile(vals, quantiles)
        # Ensure strictly increasing bin edges for discrete/low-cardinality metrics
        if np.unique(edges).size < 4:
            edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-5, 6)
        else:
            edges = np.unique(edges)
            if len(edges) < 3:
                edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-5, 5)
        counts, _ = np.histogram(vals, bins=edges)
        props = (counts / max(1, len(vals))).tolist()
        monitored_stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "bin_edges": [float(e) for e in edges],
            "bin_proportions": [float(p) for p in props],
        }

    # Pre-build deterministic 500-claim test cohort for fast /simulate-policy evaluation
    sample_idx = np.arange(min(500, len(X_test)))
    sim_cohort = [
        {
            "annual_premium": float(X_test.iloc[i]["annual_premium"]),
            "customer_tenure_months": int(X_test.iloc[i]["customer_tenure_months"]),
            "fraud_probability": round(float(test_fraud_probs[i]), 4),
            "predicted_severity_usd": round(float(test_severities[i]), 2),
        }
        for i in sample_idx
    ]

    return {
        "monitored_numeric_features": monitored_stats,
        "simulation_cohort": sim_cohort,
        "metadata": {
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "train_fraud_rate": round(float(y_fraud_train.mean()), 4),
            "fraud_benchmarks": fraud_benchmarks,
            "severity_benchmarks": severity_benchmarks,
        },
    }


def train_and_evaluate(data_path: Path, mlflow_tracking_uri: str) -> dict[str, Any]:
    """Run full preprocessing, CV benchmarking, MLflow logging, and artifact packaging."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run generate_sample_data.py first.")

    df = pd.read_csv(data_path)
    target_fraud = df["fraud_reported"].astype(int)

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        random_state=settings.RANDOM_SEED,
        stratify=target_fraud,
    )

    train_df = df.loc[train_idx].reset_index(drop=True)
    test_df = df.loc[test_idx].reset_index(drop=True)

    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(settings.TRAIN_PARQUET_PATH, index=False)
    test_df.to_parquet(settings.TEST_PARQUET_PATH, index=False)

    X_train = train_df.drop(columns=["fraud_reported", "total_claim_amount"])
    y_fraud_train = train_df["fraud_reported"].astype(int)
    y_sev_train = train_df["total_claim_amount"].astype(float)

    X_test = test_df.drop(columns=["fraud_reported", "total_claim_amount"])
    y_fraud_test = test_df["fraud_reported"].astype(int)
    y_sev_test = test_df["total_claim_amount"].astype(float)

    # Leakage-free preprocessing fitted exclusively on X_train
    preprocessor = build_preprocessor()
    X_train_trans = preprocessor.fit_transform(X_train, y_fraud_train)
    X_test_trans = preprocessor.transform(X_test)

    neg_count = int((y_fraud_train == 0).sum())
    pos_count = max(1, int((y_fraud_train == 1).sum()))
    scale_pos_weight = round(neg_count / pos_count, 3)

    # -----------------------------------------------------------------------
    # MLflow Setup
    # -----------------------------------------------------------------------
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("ClaimPulse_Dual_ML_Engine")

    fraud_benchmarks: list[dict[str, Any]] = []
    severity_benchmarks: list[dict[str, Any]] = []

    with mlflow.start_run(run_name="ClaimPulse_Production_Training"):
        mlflow.log_params(
            {
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "scale_pos_weight": scale_pos_weight,
                "xgb_learning_rate": settings.XGB_LEARNING_RATE,
                "xgb_n_estimators": settings.XGB_N_ESTIMATORS,
                "xgb_max_depth": settings.XGB_MAX_DEPTH,
                "lgbm_learning_rate": settings.LGBM_LEARNING_RATE,
                "lgbm_n_estimators": settings.LGBM_N_ESTIMATORS,
                "lgbm_num_leaves": settings.LGBM_NUM_LEAVES,
            }
        )

        # 1. Benchmark Fraud Classifiers
        xgb_base = XGBClassifier(
            n_estimators=settings.XGB_N_ESTIMATORS,
            learning_rate=settings.XGB_LEARNING_RATE,
            max_depth=settings.XGB_MAX_DEPTH,
            subsample=settings.XGB_SUBSAMPLE,
            colsample_bytree=settings.XGB_COLSAMPLE_BYTREE,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=settings.RANDOM_SEED,
            n_jobs=-1,
        )
        calibrated_xgb = CalibratedClassifierCV(
            estimator=xgb_base,
            method="isotonic",
            cv=3,
        )

        fraud_candidates: list[tuple[str, Any]] = [
            ("Logistic Regression (Baseline)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=settings.RANDOM_SEED)),
            ("Random Forest (100 Trees)", RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=settings.RANDOM_SEED, n_jobs=-1)),
            ("LightGBM Classifier", LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=settings.RANDOM_SEED, verbose=-1, n_jobs=-1)),
            ("XGBoost Classifier (Tuned & Calibrated)", calibrated_xgb),
        ]

        prod_fraud_model = None
        prod_fraud_probs = None
        for name, clf in fraud_candidates:
            clf.fit(X_train_trans, y_fraud_train)
            probs = clf.predict_proba(X_test_trans)[:, 1]
            preds = (probs >= 0.5).astype(int)
            pr_auc = round(float(average_precision_score(y_fraud_test, probs)), 4)
            roc_auc = round(float(roc_auc_score(y_fraud_test, probs)), 4)
            f1 = round(float(f1_score(y_fraud_test, preds)), 4)
            rec_5fpr = round(_recall_at_fpr(y_fraud_test.to_numpy(), probs, 0.05), 4)
            fraud_benchmarks.append(
                {
                    "model": name,
                    "pr_auc": pr_auc,
                    "roc_auc": roc_auc,
                    "f1_score": f1,
                    "recall_at_5pct_fpr": rec_5fpr,
                }
            )
            if "XGBoost Classifier" in name:
                prod_fraud_model = clf
                prod_fraud_probs = probs

        # 5-fold Stratified CV on production XGBoost architecture
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.RANDOM_SEED)
        cv_pr_aucs: list[float] = []
        cv_roc_aucs: list[float] = []
        for tr_i, val_i in skf.split(X_train_trans, y_fraud_train):
            cv_clf = XGBClassifier(
                n_estimators=220,
                learning_rate=settings.XGB_LEARNING_RATE,
                max_depth=settings.XGB_MAX_DEPTH,
                subsample=settings.XGB_SUBSAMPLE,
                colsample_bytree=settings.XGB_COLSAMPLE_BYTREE,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=settings.RANDOM_SEED,
                n_jobs=-1,
            )
            cv_clf.fit(X_train_trans[tr_i], y_fraud_train.iloc[tr_i])
            val_p = cv_clf.predict_proba(X_train_trans[val_i])[:, 1]
            cv_pr_aucs.append(float(average_precision_score(y_fraud_train.iloc[val_i], val_p)))
            cv_roc_aucs.append(float(roc_auc_score(y_fraud_train.iloc[val_i], val_p)))

        # 2. Benchmark Severity Regressors (Log-transformed indemnity target)
        y_sev_train_log = np.log1p(y_sev_train.to_numpy())
        y_sev_test_actual = y_sev_test.to_numpy()

        severity_candidates: list[tuple[str, Any]] = [
            ("Ridge Regression (Baseline)", Ridge(alpha=10.0, random_state=settings.RANDOM_SEED)),
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=100, max_depth=14, random_state=settings.RANDOM_SEED, n_jobs=-1)),
            ("XGBoost Regressor", XGBRegressor(n_estimators=280, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85, random_state=settings.RANDOM_SEED, n_jobs=-1)),
            (
                "LightGBM Regressor (Huber Loss)",
                LGBMRegressor(
                    objective="huber",
                    alpha=0.85,
                    n_estimators=settings.LGBM_N_ESTIMATORS,
                    learning_rate=settings.LGBM_LEARNING_RATE,
                    num_leaves=settings.LGBM_NUM_LEAVES,
                    subsample=settings.LGBM_SUBSAMPLE,
                    random_state=settings.RANDOM_SEED,
                    verbose=-1,
                    n_jobs=-1,
                ),
            ),
        ]

        prod_sev_model = None
        prod_sev_preds_usd = None
        for name, reg in severity_candidates:
            reg.fit(X_train_trans, y_sev_train_log)
            preds_log = reg.predict(X_test_trans)
            preds_usd = np.clip(np.expm1(preds_log), 250.0, 150000.0)
            rmse = round(float(root_mean_squared_error(y_sev_test_actual, preds_usd)), 2)
            mae = round(float(mean_absolute_error(y_sev_test_actual, preds_usd)), 2)
            r2 = round(float(r2_score(y_sev_test_actual, preds_usd)), 4)
            severity_benchmarks.append(
                {
                    "model": name,
                    "rmse_usd": rmse,
                    "mae_usd": mae,
                    "r2_score": r2,
                }
            )
            if "LightGBM Regressor" in name:
                prod_sev_model = reg
                prod_sev_preds_usd = preds_usd

        # Log primary production metrics to MLflow
        prod_f = fraud_benchmarks[-1]
        prod_s = severity_benchmarks[-1]
        mlflow.log_metrics(
            {
                "fraud_pr_auc": prod_f["pr_auc"],
                "fraud_roc_auc": prod_f["roc_auc"],
                "fraud_f1": prod_f["f1_score"],
                "fraud_recall_at_5pct_fpr": prod_f["recall_at_5pct_fpr"],
                "fraud_cv_pr_auc_mean": round(float(np.mean(cv_pr_aucs)), 4),
                "fraud_cv_pr_auc_std": round(float(np.std(cv_pr_aucs)), 4),
                "fraud_cv_roc_auc_mean": round(float(np.mean(cv_roc_aucs)), 4),
                "severity_rmse_usd": prod_s["rmse_usd"],
                "severity_mae_usd": prod_s["mae_usd"],
                "severity_r2": prod_s["r2_score"],
            }
        )

        # 3. Serialize Artifacts
        settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, settings.PREPROCESSOR_PATH)
        joblib.dump(prod_fraud_model, settings.FRAUD_MODEL_PATH)
        joblib.dump(prod_sev_model, settings.SEVERITY_MODEL_PATH)

        baseline_stats = _build_baseline_stats(
            X_train=X_train,
            X_test=X_test,
            y_fraud_train=y_fraud_train,
            test_fraud_probs=prod_fraud_probs,
            test_severities=prod_sev_preds_usd,
            fraud_benchmarks=fraud_benchmarks,
            severity_benchmarks=severity_benchmarks,
        )
        baseline_stats["metadata"]["fraud_cv_pr_auc_mean"] = round(float(np.mean(cv_pr_aucs)), 4)
        baseline_stats["metadata"]["fraud_cv_pr_auc_std"] = round(float(np.std(cv_pr_aucs)), 4)
        baseline_stats["metadata"]["artifact_hashes"] = {
            "preprocessor": _sha256_file(settings.PREPROCESSOR_PATH),
            "fraud_model": _sha256_file(settings.FRAUD_MODEL_PATH),
            "severity_model": _sha256_file(settings.SEVERITY_MODEL_PATH),
        }

        with open(settings.BASELINE_STATS_PATH, "w", encoding="utf-8") as f:
            json.dump(baseline_stats, f, indent=2)

        mlflow.log_artifact(str(settings.BASELINE_STATS_PATH))

    summary = {
        "fraud_benchmarks": fraud_benchmarks,
        "severity_benchmarks": severity_benchmarks,
        "cv_pr_auc": f"{np.mean(cv_pr_aucs):.4f} +/- {np.std(cv_pr_aucs):.4f}",
        "artifact_hashes": baseline_stats["metadata"]["artifact_hashes"],
    }
    print("\n=== Fraud Model Benchmarks ===")
    print(pd.DataFrame(fraud_benchmarks).to_string(index=False))
    print("\n=== Severity Model Benchmarks ===")
    print(pd.DataFrame(severity_benchmarks).to_string(index=False))
    print(f"\n5-Fold CV PR-AUC (XGBoost): {summary['cv_pr_auc']}")
    print(f"Artifacts saved to {settings.ARTIFACTS_DIR}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ClaimPulse dual-track ML models.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=settings.RAW_DATA_PATH,
        help="Path to raw claims CSV.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        type=str,
        default=str(settings.MLRUNS_DIR.as_uri()),
        help="MLflow tracking URI.",
    )
    args = parser.parse_args()

    # Support plain filesystem paths like ./mlruns cleanly on Windows
    uri = args.mlflow_tracking_uri
    if not (uri.startswith("http") or uri.startswith("file:") or uri.startswith("sqlite:")):
        uri = Path(uri).resolve().as_uri()

    train_and_evaluate(data_path=args.data_path, mlflow_tracking_uri=uri)


if __name__ == "__main__":
    main()
