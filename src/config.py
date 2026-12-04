"""Central configuration, domain constants, and operational thresholds for ClaimPulse."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Domain Reference Catalogs (Single Source of Truth)
# ---------------------------------------------------------------------------

AUTO_MODELS_BY_MAKE: dict[str, list[str]] = {
    "Toyota": ["Camry", "RAV4", "Corolla"],
    "Honda": ["Accord", "CR-V", "Civic"],
    "Ford": ["F-150", "Escape", "Mustang"],
    "Chevrolet": ["Silverado", "Equinox", "Malibu"],
    "BMW": ["3 Series", "X5", "5 Series"],
    "Mercedes-Benz": ["C-Class", "GLE", "E-Class"],
    "Audi": ["A4", "Q5", "A6"],
    "Nissan": ["Altima", "Rogue", "Sentra"],
    "Hyundai": ["Elantra", "Tucson", "Sonata"],
    "Kia": ["Forte", "Sportage", "Sorento"],
    "Subaru": ["Outback", "Forester", "Crosstrek"],
    "Volkswagen": ["Jetta", "Tiguan", "Passat"],
    "Jeep": ["Grand Cherokee", "Wrangler", "Cherokee"],
    "Lexus": ["RX 350", "ES 350", "NX 300"],
    "Tesla": ["Model 3", "Model Y", "Model S"],
}

AUTO_MAKE_BASE_VALUE_USD: dict[str, float] = {
    "Toyota": 31000.0,
    "Honda": 30500.0,
    "Ford": 36000.0,
    "Chevrolet": 35000.0,
    "BMW": 54000.0,
    "Mercedes-Benz": 58000.0,
    "Audi": 51000.0,
    "Nissan": 28500.0,
    "Hyundai": 27500.0,
    "Kia": 27000.0,
    "Subaru": 32500.0,
    "Volkswagen": 31500.0,
    "Jeep": 38500.0,
    "Lexus": 49500.0,
    "Tesla": 56000.0,
}

INCIDENT_TYPES: list[str] = [
    "Multi-vehicle Collision",
    "Single-vehicle Collision",
    "Vehicle Theft",
    "Parked Car",
]

COLLISION_TYPES: list[str] = [
    "Front Collision",
    "Rear Collision",
    "Side Collision",
    "None",
]

INCIDENT_SEVERITIES: list[str] = [
    "Trivial Damage",
    "Minor Damage",
    "Major Damage",
    "Total Loss",
]

AUTHORITIES_CONTACTED: list[str] = [
    "Police",
    "Fire",
    "Ambulance",
    "None",
]

POLICE_REPORT_STATUSES: list[str] = ["YES", "NO", "PENDING"]

INSURED_OCCUPATIONS: list[str] = [
    "craft-repair",
    "exec-managerial",
    "prof-specialty",
    "sales",
    "tech-support",
    "machine-op-inspct",
    "adm-clerical",
    "transport-moving",
    "handlers-cleaners",
    "protective-serv",
    "other-service",
    "farming-fishing",
]

DEDUCTIBLE_OPTIONS: list[int] = [500, 1000, 1500, 2000, 2500]
UMBRELLA_OPTIONS: list[int] = [0, 500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000]


def estimate_vehicle_market_value(auto_make: str, auto_year: int) -> float:
    """Estimate current clean market value of a vehicle with realistic depreciation."""
    base = AUTO_MAKE_BASE_VALUE_USD.get(auto_make, 32000.0)
    age = max(0, 2025 - int(auto_year))
    depreciated = base * (0.90 ** min(age, 18))
    return max(depreciated, 3500.0)


class Settings(BaseSettings):
    """Application settings loaded from environment variables with safe defaults."""

    model_config = SettingsConfigDict(env_prefix="CLAIMPULSE_", extra="ignore")

    APP_NAME: str = "ClaimPulse Enterprise Claims Intelligence & Dynamic Pricing"
    APP_VERSION: str = "1.0.0"
    RANDOM_SEED: int = 42

    # Directory & Artifact Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_PATH: Path = BASE_DIR / "data" / "raw" / "claims_historical.csv"
    PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
    TRAIN_PARQUET_PATH: Path = BASE_DIR / "data" / "processed" / "train.parquet"
    TEST_PARQUET_PATH: Path = BASE_DIR / "data" / "processed" / "test.parquet"
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    PREPROCESSOR_PATH: Path = BASE_DIR / "artifacts" / "preprocessor.joblib"
    FRAUD_MODEL_PATH: Path = BASE_DIR / "artifacts" / "fraud_model.joblib"
    SEVERITY_MODEL_PATH: Path = BASE_DIR / "artifacts" / "severity_model.joblib"
    BASELINE_STATS_PATH: Path = BASE_DIR / "artifacts" / "baseline_stats.json"
    AUDIT_LOG_PATH: Path = BASE_DIR / "artifacts" / "audit_ledger.jsonl"
    DRIFT_STATE_PATH: Path = BASE_DIR / "artifacts" / "live_drift_state.json"
    STATIC_DIR: Path = BASE_DIR / "static"
    MLRUNS_DIR: Path = BASE_DIR / "mlruns"

    # Triage Operating Thresholds
    AUTO_APPROVE_FRAUD_THRESHOLD: float = 0.15
    AUTO_APPROVE_SEVERITY_CAP: float = 7500.0
    SIU_FRAUD_THRESHOLD: float = 0.65
    SIU_SEVERITY_THRESHOLD: float = 50000.0

    # Actuarial Pricing Parameters
    CONTINGENCY_MARGIN: float = 0.10
    EXPENSE_RATIO: float = 0.22
    PROFIT_MARGIN: float = 0.05
    CREDIBILITY_K: float = 24.0
    CREDIBILITY_MIN: float = 0.15
    CREDIBILITY_MAX: float = 0.95

    # Population Drift (PSI) Thresholds
    PSI_WARNING_THRESHOLD: float = 0.10
    PSI_CRITICAL_THRESHOLD: float = 0.25

    # Model Hyperparameters
    XGB_LEARNING_RATE: float = 0.05
    XGB_N_ESTIMATORS: int = 320
    XGB_MAX_DEPTH: int = 5
    XGB_SUBSAMPLE: float = 0.85
    XGB_COLSAMPLE_BYTREE: float = 0.85

    LGBM_LEARNING_RATE: float = 0.05
    LGBM_N_ESTIMATORS: int = 360
    LGBM_NUM_LEAVES: int = 47
    LGBM_SUBSAMPLE: float = 0.85


settings = Settings()
