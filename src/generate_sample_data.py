"""Seeded synthetic P&C auto insurance claims dataset generator."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from src.config import (
    AUTHORITIES_CONTACTED,
    AUTO_MODELS_BY_MAKE,
    COLLISION_TYPES,
    DEDUCTIBLE_OPTIONS,
    INCIDENT_SEVERITIES,
    INCIDENT_TYPES,
    INSURED_OCCUPATIONS,
    POLICE_REPORT_STATUSES,
    UMBRELLA_OPTIONS,
    estimate_vehicle_market_value,
    settings,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_claims_dataset(
    n_records: int = 25000,
    seed: int = settings.RANDOM_SEED,
) -> pd.DataFrame:
    """Generate realistic P&C auto claims with correlated fraud rings and heavy-tailed severity."""
    rng = np.random.default_rng(seed)
    fake = Faker()
    fake.seed_instance(seed)

    # 1. Policyholder & Policy Attributes
    policy_nums = rng.choice(np.arange(1_000_000, 9_999_999), size=n_records, replace=False)
    policy_id = [f"POL-{num:07d}" for num in policy_nums]

    customer_age = np.clip(rng.normal(41.5, 13.0, size=n_records).round(), 18, 85).astype(int)
    max_possible_tenure = np.clip((customer_age - 18) * 12, 6, 360)
    raw_tenure = rng.gamma(shape=2.1, scale=32.0, size=n_records).round()
    customer_tenure_months = np.clip(raw_tenure, 0, max_possible_tenure).astype(int)

    # Inject opportunistic short-tenure segment (<= 3 months)
    short_tenure_mask = rng.random(n_records) < 0.08
    customer_tenure_months = np.where(
        short_tenure_mask, rng.integers(0, 4, size=n_records), customer_tenure_months
    )

    past_claims_count = np.clip(
        rng.poisson(lam=0.55 + 0.004 * customer_tenure_months, size=n_records),
        0,
        8,
    ).astype(int)

    # 2. Vehicle Attributes (15 OEMs, 45 models)
    makes = list(AUTO_MODELS_BY_MAKE.keys())
    make_probs = np.array(
        [0.12, 0.11, 0.11, 0.09, 0.06, 0.05, 0.05, 0.07, 0.07, 0.06, 0.05, 0.05, 0.05, 0.03, 0.03]
    )
    make_probs /= make_probs.sum()
    auto_make = rng.choice(makes, size=n_records, p=make_probs)
    auto_model = np.array(
        [rng.choice(AUTO_MODELS_BY_MAKE[m]) for m in auto_make], dtype=object
    )
    auto_year = np.clip(
        2024 - rng.geometric(p=0.16, size=n_records) + 1, 2005, 2024
    ).astype(int)

    asset_values = np.array(
        [estimate_vehicle_market_value(m, y) for m, y in zip(auto_make, auto_year, strict=True)],
        dtype=float,
    )

    deductible = rng.choice(
        DEDUCTIBLE_OPTIONS, size=n_records, p=[0.28, 0.36, 0.18, 0.12, 0.06]
    ).astype(int)
    umbrella_limit = rng.choice(
        UMBRELLA_OPTIONS, size=n_records, p=[0.55, 0.12, 0.15, 0.09, 0.05, 0.04]
    ).astype(int)

    # Premium scales with vehicle value, age risk, prior claims, and deductible discount
    age_factor = np.where(customer_age < 26, 1.32, np.where(customer_age > 68, 1.12, 1.0))
    deductible_factor = 1.0 - (deductible - 500) / 8000.0
    base_prem = (
        650.0
        + 0.024 * asset_values * age_factor * deductible_factor
        + 165.0 * past_claims_count
        + rng.normal(0, 140.0, size=n_records)
    )
    annual_premium = np.clip(base_prem, 400.0, 7500.0).round(2)

    insured_occupation = rng.choice(INSURED_OCCUPATIONS, size=n_records)

    # Financial liquidity indicators (zero-inflated)
    has_gains = rng.random(n_records) < 0.28
    capital_gains = np.where(
        has_gains,
        np.clip(rng.gamma(2.0, 14000.0, size=n_records), 0.0, 100000.0),
        0.0,
    ).round(2)

    has_loss = rng.random(n_records) < 0.30
    capital_loss = np.where(
        has_loss,
        -np.clip(rng.gamma(2.0, 11500.0, size=n_records), 0.0, 75000.0),
        0.0,
    ).round(2)

    # 3. Incident Attributes
    incident_type = rng.choice(
        INCIDENT_TYPES, size=n_records, p=[0.42, 0.31, 0.12, 0.15]
    )

    collision_type = np.empty(n_records, dtype=object)
    for i, itype in enumerate(incident_type):
        if itype in ("Vehicle Theft", "Parked Car"):
            collision_type[i] = rng.choice(COLLISION_TYPES, p=[0.12, 0.13, 0.15, 0.60])
        else:
            collision_type[i] = rng.choice(COLLISION_TYPES[:3], p=[0.38, 0.34, 0.28])

    incident_severity = rng.choice(
        INCIDENT_SEVERITIES, size=n_records, p=[0.18, 0.36, 0.32, 0.14]
    )

    number_of_vehicles_involved = np.where(
        incident_type == "Multi-vehicle Collision",
        rng.choice([2, 3, 4, 5], size=n_records, p=[0.66, 0.22, 0.09, 0.03]),
        1,
    ).astype(int)

    # Rush-hour peaks + late night tail
    hour_probs = np.array([
        0.030, 0.028, 0.032, 0.026, 0.020, 0.024,
        0.035, 0.055, 0.068, 0.052, 0.044, 0.045,
        0.050, 0.048, 0.050, 0.056, 0.064, 0.074,
        0.068, 0.052, 0.042, 0.035, 0.032, 0.030,
    ])
    hour_probs /= hour_probs.sum()
    incident_hour_of_the_day = rng.choice(np.arange(24), size=n_records, p=hour_probs).astype(int)

    # Authorities & witnesses correlated with severity
    is_severe = np.isin(incident_severity, ["Major Damage", "Total Loss"])
    authorities_contacted = np.empty(n_records, dtype=object)
    for i in range(n_records):
        if incident_type[i] == "Vehicle Theft":
            authorities_contacted[i] = rng.choice(AUTHORITIES_CONTACTED, p=[0.74, 0.04, 0.02, 0.20])
        elif is_severe[i]:
            authorities_contacted[i] = rng.choice(AUTHORITIES_CONTACTED, p=[0.56, 0.14, 0.16, 0.14])
        else:
            authorities_contacted[i] = rng.choice(AUTHORITIES_CONTACTED, p=[0.38, 0.04, 0.05, 0.53])

    witnesses = np.clip(
        rng.poisson(lam=np.where(incident_type == "Multi-vehicle Collision", 1.5, 0.7)),
        0,
        4,
    ).astype(int)

    police_report_available = np.empty(n_records, dtype=object)
    for i in range(n_records):
        if authorities_contacted[i] == "Police":
            police_report_available[i] = rng.choice(POLICE_REPORT_STATUSES, p=[0.76, 0.10, 0.14])
        elif authorities_contacted[i] == "None":
            police_report_available[i] = rng.choice(POLICE_REPORT_STATUSES, p=[0.12, 0.72, 0.16])
        else:
            police_report_available[i] = rng.choice(POLICE_REPORT_STATUSES, p=[0.46, 0.34, 0.20])

    bodily_injuries = np.where(
        incident_type == "Parked Car",
        0,
        np.where(
            incident_severity == "Total Loss",
            rng.choice([0, 1, 2, 3], size=n_records, p=[0.30, 0.38, 0.22, 0.10]),
            np.where(
                incident_severity == "Major Damage",
                rng.choice([0, 1, 2, 3], size=n_records, p=[0.48, 0.32, 0.15, 0.05]),
                rng.choice([0, 1, 2, 3], size=n_records, p=[0.84, 0.13, 0.02, 0.01]),
            ),
        ),
    ).astype(int)

    # Reporting delay (0..45 days) with delayed cluster
    days_to_report = np.clip(
        np.where(
            rng.random(n_records) < 0.20,
            rng.integers(12, 46, size=n_records),
            rng.gamma(shape=1.4, scale=2.5, size=n_records).round(),
        ),
        0,
        45,
    ).astype(int)

    # 4. Compute Latent Fraud Propensity (~24% fraud rate)
    prior_velocity = past_claims_count / (customer_tenure_months / 12.0 + 1.0)
    is_late_night = np.isin(incident_hour_of_the_day, [0, 1, 2, 3, 4]).astype(float)
    no_police = (police_report_available == "NO").astype(float)
    no_witness = (witnesses == 0).astype(float)
    short_tenure = (customer_tenure_months <= 4).astype(float)
    high_delay = np.clip((days_to_report - 10) / 15.0, 0.0, 2.0)
    financial_stress = np.clip(-capital_loss / 35000.0, 0.0, 1.5)
    unverified_major = (
        is_severe & (authorities_contacted == "None") & (witnesses == 0)
    ).astype(float)

    # Base structural damage estimate (before fraud padding)
    sev_base_map = {
        "Trivial Damage": 1350.0,
        "Minor Damage": 4400.0,
        "Major Damage": 19500.0,
        "Total Loss": 0.0,  # Computed from asset value
    }
    base_damage = np.array([sev_base_map[s] for s in incident_severity], dtype=float)
    total_loss_mask = incident_severity == "Total Loss"
    base_damage = np.where(
        total_loss_mask,
        asset_values * rng.uniform(0.78, 1.08, size=n_records),
        base_damage * (0.55 + 0.45 * (asset_values / 35000.0)),
    )
    injury_cost = bodily_injuries * rng.uniform(4200.0, 9500.0, size=n_records)
    multi_car_cost = (number_of_vehicles_involved - 1) * rng.uniform(2200.0, 5200.0, size=n_records)
    collision_factor = np.where(
        collision_type == "Front Collision",
        1.12,
        np.where(collision_type == "Side Collision", 1.06, np.where(collision_type == "Rear Collision", 0.96, 0.88)),
    )
    theft_boost = np.where(incident_type == "Vehicle Theft", 0.35 * asset_values, 0.0)
    umbrella_tail = np.where(
        (umbrella_limit >= 1_000_000) & (bodily_injuries >= 2),
        rng.uniform(3000.0, 14000.0, size=n_records),
        0.0,
    )

    legit_gross_damage = (
        base_damage * collision_factor + injury_cost + multi_car_cost + theft_boost + umbrella_tail
    )
    # Deductible impact
    legit_net_damage = np.maximum(250.0, legit_gross_damage - 0.65 * deductible)

    # Fraud intent logit combining domain red flags + inflated claim-to-asset ratio
    prelim_claim_asset_ratio = legit_net_damage / (asset_values + 1.0)
    fraud_logit = (
        -2.15
        + 1.65 * short_tenure
        + 1.25 * high_delay
        + 1.10 * is_late_night * no_witness
        + 1.05 * no_police * no_witness
        + 1.30 * unverified_major
        + 0.72 * np.clip(prior_velocity - 0.8, 0.0, 3.0)
        + 0.68 * financial_stress
        + 0.75 * np.clip(prelim_claim_asset_ratio - 0.85, 0.0, 2.0)
        + 0.55 * ((incident_type == "Single-vehicle Collision") & (incident_severity == "Total Loss")).astype(float)
        - 0.75 * ((police_report_available == "YES") & (witnesses >= 2)).astype(float)
        - 0.45 * np.clip(customer_tenure_months / 120.0, 0.0, 1.5)
        + rng.normal(0.0, 0.45, size=n_records)
    )
    fraud_prob_true = _sigmoid(fraud_logit)
    fraud_reported = (rng.random(n_records) < fraud_prob_true).astype(int)

    # Fraudulent claims often pad requested/settled amount before audit;
    # reported_claim_amount is the FNOL intake demand (noisy + fraud padding).
    noise_mult = rng.lognormal(mean=0.0, sigma=0.14, size=n_records)
    fraud_padding = np.where(
        fraud_reported == 1, rng.uniform(1.18, 1.62, size=n_records), 1.0
    )

    total_claim_amount = np.clip(
        legit_net_damage * noise_mult * np.where(fraud_reported == 1, rng.uniform(1.05, 1.28, size=n_records), 1.0),
        250.0,
        125000.0,
    ).round(2)

    reported_claim_amount = np.clip(
        legit_net_damage * fraud_padding * rng.normal(1.0, 0.08, size=n_records),
        250.0,
        135000.0,
    ).round(2)

    df = pd.DataFrame(
        {
            "policy_id": policy_id,
            "customer_age": customer_age,
            "customer_tenure_months": customer_tenure_months,
            "annual_premium": annual_premium,
            "deductible": deductible,
            "umbrella_limit": umbrella_limit,
            "auto_make": auto_make,
            "auto_model": auto_model,
            "auto_year": auto_year,
            "incident_type": incident_type,
            "collision_type": collision_type,
            "incident_severity": incident_severity,
            "authorities_contacted": authorities_contacted,
            "incident_hour_of_the_day": incident_hour_of_the_day,
            "number_of_vehicles_involved": number_of_vehicles_involved,
            "witnesses": witnesses,
            "police_report_available": police_report_available,
            "bodily_injuries": bodily_injuries,
            "capital_gains": capital_gains,
            "capital_loss": capital_loss,
            "past_claims_count": past_claims_count,
            "days_to_report": days_to_report,
            "insured_occupation": insured_occupation,
            "reported_claim_amount": reported_claim_amount,
            "fraud_reported": fraud_reported,
            "total_claim_amount": total_claim_amount,
        }
    )

    return df


def main() -> tuple[Path, int, float]:
    parser = argparse.ArgumentParser(description="Generate synthetic ClaimPulse insurance dataset.")
    parser.add_argument("--records", type=int, default=25000, help="Number of claim records.")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.RAW_DATA_PATH,
        help="Destination CSV path.",
    )
    parser.add_argument("--seed", type=int, default=settings.RANDOM_SEED, help="Random seed.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_claims_dataset(n_records=args.records, seed=args.seed)
    df.to_csv(args.output, index=False)

    fraud_rate = float(df["fraud_reported"].mean())
    print(
        f"Generated {len(df):,} records -> {args.output} "
        f"(Fraud Rate: {fraud_rate:.2%}, Mean Severity: ${df['total_claim_amount'].mean():,.2f})"
    )
    return args.output, len(df), fraud_rate


if __name__ == "__main__":
    main()
