"""Explainable AI (XAI) engine using fast TreeSHAP and human-readable adjuster briefs."""

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.data_pipeline import DomainFeatureEngineer, get_transformed_feature_names


class ExplainabilityEngine:
    """Computes exact TreeSHAP attributions and translates them into adverse-action briefs."""

    def __init__(self, model: Any, preprocessor: Any) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names: list[str] = get_transformed_feature_names(preprocessor)
        self.domain_engineer = DomainFeatureEngineer()
        self.explainers: list[shap.TreeExplainer] = self._init_explainers(model)

    @staticmethod
    def _init_explainers(model: Any) -> list[shap.TreeExplainer]:
        """Extract underlying tree boosters (handles CalibratedClassifierCV transparently)."""
        tree_models: list[Any] = []
        if hasattr(model, "calibrated_classifiers_"):
            for cc in model.calibrated_classifiers_:
                est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
                if est is not None:
                    tree_models.append(est)
        else:
            tree_models.append(model)

        return [shap.TreeExplainer(m) for m in tree_models]

    def _raw_shap_values(self, X_trans: np.ndarray) -> np.ndarray:
        """Compute mean Shapley values across calibrated tree estimators."""
        shap_arrays: list[np.ndarray] = []
        for explainer in self.explainers:
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            sv = np.asarray(sv, dtype=float)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            shap_arrays.append(sv)
        return np.mean(shap_arrays, axis=0)

    @staticmethod
    def _group_feature_key(feature_name: str) -> str:
        """Map one-hot expanded column names back to their canonical domain feature."""
        prefixes = [
            "auto_make_",
            "incident_type_",
            "collision_type_",
            "incident_severity_",
            "authorities_contacted_",
            "police_report_available_",
        ]
        for pref in prefixes:
            if feature_name.startswith(pref):
                return pref[:-1]
        return feature_name

    @staticmethod
    def _describe_driver(
        group: str,
        phi: float,
        row: pd.Series,
        eng_row: pd.Series,
    ) -> str:
        """Generate a concise, domain-grounded natural-language explanation for a SHAP driver."""
        direction = "elevates" if phi >= 0 else "mitigates"
        sign_val = f"{phi:+.3f}"

        if group == "claim_to_asset_value_ratio":
            pct = float(eng_row.get("claim_to_asset_value_ratio", 0.0)) * 100.0
            return f"Claim intake represents {pct:.0f}% of estimated vehicle market value ({sign_val})."
        if group == "claim_to_premium_ratio":
            ratio = float(eng_row.get("claim_to_premium_ratio", 0.0))
            return f"Claim-to-annual-premium leverage ratio is {ratio:.1f}x ({sign_val})."
        if group in ("days_to_report", "days_to_report_delay"):
            days = int(row.get("days_to_report", 0))
            return f"{days}-day reporting latency between incident and FNOL intake ({sign_val})."
        if group == "witness_police_consistency_score":
            w = int(row.get("witnesses", 0))
            pol = str(row.get("police_report_available", "NO")).upper()
            return f"Corroboration profile: {w} witness(es) with police report status '{pol}' ({sign_val})."
        if group == "police_report_available":
            pol = str(row.get("police_report_available", "NO")).upper()
            return f"Official police report availability is '{pol}' ({sign_val})."
        if group == "witnesses":
            w = int(row.get("witnesses", 0))
            return f"{w} neutral third-party witness(es) recorded at scene ({sign_val})."
        if group in ("customer_tenure_months", "policy_tenure_days"):
            months = int(row.get("customer_tenure_months", 0))
            return f"Policyholder continuous tenure of {months} months ({sign_val})."
        if group in ("prior_claims_velocity", "past_claims_count"):
            cnt = int(row.get("past_claims_count", 0))
            vel = float(eng_row.get("prior_claims_velocity", 0.0))
            return f"Prior claims history of {cnt} claim(s) (velocity {vel:.2f}/yr) ({sign_val})."
        if group in ("incident_hour_of_the_day", "incident_hour_sin", "incident_hour_cos"):
            hr = int(row.get("incident_hour_of_the_day", 12))
            return f"Incident occurred at {hr:02d}:00 local time ({sign_val})."
        if group == "incident_severity":
            sev = str(row.get("incident_severity", "Unknown"))
            return f"Initial scene severity assessed as '{sev}' ({sign_val})."
        if group == "authorities_contacted":
            auth = str(row.get("authorities_contacted", "None"))
            return f"Emergency authority dispatch status: '{auth}' ({sign_val})."
        if group == "incident_type":
            itype = str(row.get("incident_type", "Unknown"))
            return f"Claim trigger classified as '{itype}' ({sign_val})."
        if group in ("capital_loss", "net_capital_position"):
            loss = float(row.get("capital_loss", 0.0))
            return f"Declared financial capital loss exposure of ${abs(loss):,.0f} ({sign_val})."
        if group == "bodily_injuries":
            inj = int(row.get("bodily_injuries", 0))
            return f"{inj} bodily injury count reported across involved parties ({sign_val})."

        label = group.replace("_", " ").title()
        return f"{label} {direction} predicted fraud propensity ({sign_val})."

    def explain_instance(
        self,
        raw_df: pd.DataFrame,
        fraud_prob: float,
        triage_route: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        """Compute Top-3 positive and negative SHAP drivers plus an adjuster brief."""
        X_trans = self.preprocessor.transform(raw_df)
        shap_row = self._raw_shap_values(X_trans)[0]

        eng_df = self.domain_engineer.transform(raw_df)
        raw_row = raw_df.iloc[0]
        eng_row = eng_df.iloc[0]

        # Aggregate one-hot encoded attributions to domain-level features
        grouped_phi: dict[str, float] = {}
        for fname, phi in zip(self.feature_names, shap_row, strict=True):
            gkey = self._group_feature_key(fname)
            # Merge duplicate latency / tenure aliases cleanly
            if gkey == "days_to_report_delay":
                gkey = "days_to_report"
            elif gkey == "policy_tenure_days":
                gkey = "customer_tenure_months"
            elif gkey in ("incident_hour_sin", "incident_hour_cos"):
                gkey = "incident_hour_of_the_day"
            grouped_phi[gkey] = grouped_phi.get(gkey, 0.0) + float(phi)

        pos_items = sorted(
            [(k, v) for k, v in grouped_phi.items() if v > 0.0],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        neg_items = sorted(
            [(k, v) for k, v in grouped_phi.items() if v < 0.0],
            key=lambda x: x[1],
        )[:3]

        pos_drivers = [
            {
                "feature": k,
                "attribution": round(v, 4),
                "description": self._describe_driver(k, v, raw_row, eng_row),
            }
            for k, v in pos_items
        ]
        neg_drivers = [
            {
                "feature": k,
                "attribution": round(v, 4),
                "description": self._describe_driver(k, v, raw_row, eng_row),
            }
            for k, v in neg_items
        ]

        lead_risk = pos_drivers[0]["description"] if pos_drivers else "No material positive fraud accelerators detected."
        lead_mit = neg_drivers[0]["description"] if neg_drivers else "Limited corroborating risk mitigators present."

        if triage_route == "SIU_FRAUD_INVESTIGATION":
            action_text = "Immediate SIU forensic hold recommended prior to any indemnity disbursement."
        elif triage_route == "AUTO_APPROVE":
            action_text = "Eligible for straight-through digital settlement under 2-hour SLA."
        else:
            action_text = "Route to desk adjuster for standard physical inspection and invoice verification."

        brief = (
            f"Triage assigned to {triage_route} (P(Fraud) = {fraud_prob:.1%}). "
            f"Primary risk driver: {lead_risk} "
            f"Primary mitigating factor: {lead_mit} {action_text}"
        )
        return pos_drivers, neg_drivers, brief
