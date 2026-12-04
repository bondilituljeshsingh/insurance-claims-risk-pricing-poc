"""Actuarial dynamic pricing, triage routing, what-if simulation, and PSI drift engine."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import settings
from src.data_pipeline import DomainFeatureEngineer


class ActuarialEngine:
    """Encapsulates classical Bühlmann credibility pricing, triage rules, and PSI monitoring."""

    def __init__(
        self,
        baseline_stats_path: Path | None = None,
        drift_state_path: Path | None = None,
    ) -> None:
        self.baseline_stats: dict[str, Any] = {}
        self.live_observations: dict[str, list[float]] = {}
        self.drift_state_path = Path(drift_state_path) if drift_state_path is not None else None
        if baseline_stats_path is not None and Path(baseline_stats_path).exists():
            with open(baseline_stats_path, encoding="utf-8") as f:
                self.baseline_stats = json.load(f)
            for feat in self.baseline_stats.get("monitored_numeric_features", {}):
                self.live_observations[feat] = []
        if self.drift_state_path is not None and self.drift_state_path.exists():
            try:
                with open(self.drift_state_path, encoding="utf-8") as f:
                    saved = json.load(f)
                for feat in self.live_observations:
                    if isinstance(saved.get(feat), list):
                        self.live_observations[feat] = [float(v) for v in saved[feat][-5000:]]
            except (OSError, ValueError):
                pass

    def _save_drift_state(self) -> None:
        if self.drift_state_path is None:
            return
        self.drift_state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.drift_state_path, "w", encoding="utf-8") as f:
            json.dump(self.live_observations, f)

    def reset_observations(self) -> None:
        """Clear live PSI observation window and persist reset state."""
        for key in self.live_observations:
            self.live_observations[key] = []
        self._save_drift_state()

    @staticmethod
    def resolve_risk_tier(fraud_prob: float, severity_estimate: float) -> tuple[str, float]:
        """Map predicted fraud probability and severity to risk tier label and multiplier."""
        if fraud_prob >= 0.70:
            return "Severe Exposure Surcharge", 1.85
        if fraud_prob >= 0.35:
            return "Substandard Risk Tier", 1.35
        if fraud_prob < 0.10 and severity_estimate < 3000.0:
            return "Preferred Tier", 0.85
        return "Standard Tier", 1.00

    def calculate_renewal(
        self,
        base_premium: float,
        fraud_prob: float,
        severity_estimate: float,
        tenure_months: int,
        expense_profit_multiplier: float | None = None,
    ) -> tuple[float, str]:
        """Compute credibility-blended renewal premium and assigned risk tier."""
        pure_premium = max(0.0, fraud_prob) * max(0.0, severity_estimate)

        if expense_profit_multiplier is not None:
            loaded_risk_premium = pure_premium * (1.0 + settings.CONTINGENCY_MARGIN) * expense_profit_multiplier
        else:
            denom = max(0.10, 1.0 - settings.EXPENSE_RATIO - settings.PROFIT_MARGIN)
            loaded_risk_premium = (pure_premium * (1.0 + settings.CONTINGENCY_MARGIN)) / denom

        # Bühlmann credibility factor alpha = N / (N + K), bounded in [0.15, 0.95]
        raw_cred = tenure_months / (tenure_months + settings.CREDIBILITY_K)
        alpha_cred = float(np.clip(raw_cred, settings.CREDIBILITY_MIN, settings.CREDIBILITY_MAX))

        tier_label, phi_tier = self.resolve_risk_tier(fraud_prob, severity_estimate)

        renewal_premium = (
            alpha_cred * loaded_risk_premium
            + (1.0 - alpha_cred) * base_premium * phi_tier
        )
        # Apply P&C rate-corridor floor (max 20% preferred discount) and absolute minimum
        floor_premium = max(350.0, 0.80 * base_premium)
        renewal_premium = max(floor_premium, float(renewal_premium))
        return round(renewal_premium, 2), tier_label

    @staticmethod
    def resolve_triage(
        fraud_prob: float,
        severity: float,
        reported_amount: float | None = None,
        incident_type: str | None = None,
        witnesses: int | None = None,
        police_report_available: str | None = None,
        fraud_cutoff: float = settings.AUTO_APPROVE_FRAUD_THRESHOLD,
        siu_fraud_cutoff: float = settings.SIU_FRAUD_THRESHOLD,
        auto_approve_cap: float = settings.AUTO_APPROVE_SEVERITY_CAP,
        siu_severity_cap: float = settings.SIU_SEVERITY_THRESHOLD,
    ) -> str:
        """Route incoming claim into AUTO_APPROVE, STANDARD_REVIEW, or SIU_FRAUD_INVESTIGATION."""
        effective_severity = max(severity, float(reported_amount)) if reported_amount is not None else severity

        unverified_single = (
            incident_type == "Single-vehicle Collision"
            and (witnesses is None or witnesses == 0)
            and (police_report_available or "NO").upper() == "NO"
        )

        if fraud_prob >= siu_fraud_cutoff or (effective_severity >= siu_severity_cap and (unverified_single or fraud_prob >= 0.35)):
            return "SIU_FRAUD_INVESTIGATION"
        if fraud_prob < fraud_cutoff and severity < auto_approve_cap and (reported_amount is None or reported_amount < auto_approve_cap * 1.25):
            return "AUTO_APPROVE"
        return "STANDARD_REVIEW"

    def record_observation(self, raw_df: pd.DataFrame) -> None:
        """Append engineered features from incoming inference payload(s) for live PSI tracking."""
        if not self.baseline_stats:
            return
        engineered = DomainFeatureEngineer().transform(raw_df)
        monitored = self.baseline_stats.get("monitored_numeric_features", {})
        for feat in monitored:
            if feat in engineered.columns:
                vals = pd.to_numeric(engineered[feat], errors="coerce").dropna().tolist()
                buf = self.live_observations.setdefault(feat, [])
                buf.extend(float(v) for v in vals)
                if len(buf) > 5000:
                    self.live_observations[feat] = buf[-5000:]
        self._save_drift_state()

    @staticmethod
    def compute_psi_from_bins(
        expected_props: list[float],
        bin_edges: list[float],
        actual_values: np.ndarray,
    ) -> float:
        """Compute Population Stability Index (PSI) with epsilon smoothing."""
        if len(actual_values) == 0:
            return 0.0
        eps = 1e-4
        edges = np.array(bin_edges, dtype=float)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(actual_values, bins=edges)
        actual_props = np.maximum(counts / max(1, len(actual_values)), eps)
        actual_props /= actual_props.sum()
        exp_props = np.maximum(np.array(expected_props, dtype=float), eps)
        exp_props /= exp_props.sum()
        psi = float(np.sum((actual_props - exp_props) * np.log(actual_props / exp_props)))
        return max(0.0, round(psi, 4))

    def compute_population_drift(self) -> dict[str, Any]:
        """Evaluate PSI and Z-score shifts across monitored features vs. training baseline."""
        monitored = self.baseline_stats.get("monitored_numeric_features", {})
        features_report: dict[str, dict[str, Any]] = {}
        max_psi = 0.0
        total_observations = 0

        for feat, stats in monitored.items():
            obs = np.array(self.live_observations.get(feat, []), dtype=float)
            n_obs = len(obs)
            total_observations = max(total_observations, n_obs)

            if n_obs >= 5:
                psi = self.compute_psi_from_bins(
                    stats["bin_proportions"], stats["bin_edges"], obs
                )
                live_mean = float(np.mean(obs))
                live_std = float(np.std(obs))
                base_std = max(float(stats["std"]), 1e-6)
                z_score = round((live_mean - float(stats["mean"])) / base_std, 3)
            else:
                psi = 0.0
                live_mean = float(stats["mean"])
                live_std = float(stats["std"])
                z_score = 0.0

            max_psi = max(max_psi, psi)
            if psi >= settings.PSI_CRITICAL_THRESHOLD:
                status = "CRITICAL_DRIFT"
            elif psi >= settings.PSI_WARNING_THRESHOLD:
                status = "MARGINAL_SHIFT"
            else:
                status = "STABLE"

            features_report[feat] = {
                "psi": psi,
                "z_score": z_score,
                "status": status,
                "baseline_mean": round(float(stats["mean"]), 3),
                "baseline_std": round(float(stats["std"]), 3),
                "live_mean": round(live_mean, 3),
                "live_std": round(live_std, 3),
                "sample_size": n_obs,
            }

        if max_psi >= settings.PSI_CRITICAL_THRESHOLD:
            overall_status = "CRITICAL_DRIFT"
            recommendation = "PSI >= 0.25 detected. Trigger immediate pipeline recalibration and retraining."
        elif max_psi >= settings.PSI_WARNING_THRESHOLD:
            overall_status = "MARGINAL_SHIFT"
            recommendation = "Marginal covariate shift (0.10 <= PSI < 0.25). Inspect intake demographics."
        else:
            overall_status = "STABLE"
            recommendation = "Feature distributions remain aligned with training baseline."

        return {
            "overall_status": overall_status,
            "max_psi": round(max_psi, 4),
            "observation_count": total_observations,
            "thresholds": {
                "warning": settings.PSI_WARNING_THRESHOLD,
                "critical": settings.PSI_CRITICAL_THRESHOLD,
            },
            "recommendation": recommendation,
            "features": features_report,
            "baseline_metadata": self.baseline_stats.get("metadata", {}),
        }

    def simulate_policy_cohort(
        self,
        fraud_cutoff: float = 0.65,
        auto_approve_cap: float = 7500.0,
        expense_profit_load: float = 1.25,
        auto_approve_fraud_floor: float = 0.15,
        cohort_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Simulate portfolio KPI impact across operational thresholds on validation claims."""
        if cohort_df is None or cohort_df.empty:
            # Synthesize deterministic representative 1,000-claim portfolio from baseline summary
            rng = np.random.default_rng(settings.RANDOM_SEED)
            n = 1000
            fraud_probs = np.clip(rng.beta(1.2, 3.8, size=n), 0.01, 0.99)
            severities = np.clip(rng.lognormal(mean=8.85, sigma=0.92, size=n), 350.0, 95000.0)
            base_premiums = np.clip(rng.normal(1480.0, 460.0, size=n), 450.0, 6500.0)
            tenures = rng.integers(1, 240, size=n)
        else:
            n = len(cohort_df)
            fraud_probs = cohort_df["fraud_probability"].to_numpy(dtype=float)
            severities = cohort_df["predicted_severity_usd"].to_numpy(dtype=float)
            base_premiums = cohort_df["annual_premium"].to_numpy(dtype=float)
            tenures = cohort_df["customer_tenure_months"].to_numpy(dtype=int)

        auto_count = 0
        siu_count = 0
        std_count = 0
        total_renewals = 0.0
        expected_indemnity_paid = 0.0

        for fp, sev, bp, ten in zip(fraud_probs, severities, base_premiums, tenures, strict=True):
            route = self.resolve_triage(
                fraud_prob=float(fp),
                severity=float(sev),
                fraud_cutoff=auto_approve_fraud_floor,
                siu_fraud_cutoff=fraud_cutoff,
                auto_approve_cap=auto_approve_cap,
            )
            if route == "AUTO_APPROVE":
                auto_count += 1
                expected_indemnity_paid += float(sev) * (1.0 - 0.10 * float(fp))
            elif route == "SIU_FRAUD_INVESTIGATION":
                siu_count += 1
                # SIU intercepts ~68% of fraudulent indemnity leakage
                expected_indemnity_paid += float(sev) * (1.0 - 0.68 * float(fp))
            else:
                std_count += 1
                expected_indemnity_paid += float(sev) * (1.0 - 0.28 * float(fp))

            ren, _ = self.calculate_renewal(
                base_premium=float(bp),
                fraud_prob=float(fp),
                severity_estimate=float(sev),
                tenure_months=int(ten),
                expense_profit_multiplier=expense_profit_load,
            )
            total_renewals += ren

        auto_rate = (auto_count / n) * 100.0
        siu_rate = (siu_count / n) * 100.0
        # Assume 250 claims/day enterprise intake volume and $420 LAE saved per auto-approved claim
        daily_siu_volume = round((siu_count / n) * 250.0, 1)
        annual_lae_savings = round((auto_count / n) * 250.0 * 260.0 * 420.0, 2)
        # Scale claim severity by ~11% annualized P&C auto policy claim frequency for book loss ratio
        annual_claim_frequency = 0.11
        projected_book_incurred = expected_indemnity_paid * annual_claim_frequency
        simulated_loss_ratio = round((projected_book_incurred / max(total_renewals, 1.0)) * 100.0, 2)

        return {
            "cohort_size": n,
            "params": {
                "fraud_cutoff": fraud_cutoff,
                "auto_approve_cap": auto_approve_cap,
                "expense_profit_load": expense_profit_load,
            },
            "auto_approval_rate_pct": round(auto_rate, 2),
            "standard_review_rate_pct": round((std_count / n) * 100.0, 2),
            "siu_escalation_rate_pct": round(siu_rate, 2),
            "projected_daily_siu_volume": daily_siu_volume,
            "estimated_annual_lae_savings_usd": annual_lae_savings,
            "simulated_loss_ratio_pct": simulated_loss_ratio,
            "avg_indicated_renewal_usd": round(total_renewals / n, 2),
        }
