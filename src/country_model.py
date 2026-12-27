import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import DATA_DIR, IOC_TO_ISO3, _iso3_to_continent

OPENING_CEREMONY = pd.Timestamp("2024-07-26")

FEATURES = [
    "num_athletes",
    "num_sports",
    "num_events",
    "num_teams",
    "num_coaches",
    "female_share",
    "mean_age",
    "std_age",
]

FEATURE_LABELS = {
    "num_athletes": "Delegation size (athletes)",
    "num_sports": "Sports entered",
    "num_events": "Events entered",
    "num_teams": "Team entries",
    "num_coaches": "Registered coaches",
    "female_share": "Female athlete share",
    "mean_age": "Average athlete age",
    "std_age": "Age spread (std dev)",
}

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "country_medal_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "country_medal_metrics.json"

EXTRA_IOC_TO_ISO3 = {
    "ANG": "AGO",
    "ANT": "ATG",
    "ARU": "ABW",
    "ASA": "ASM",
    "BAH": "BHS",
    "BAN": "BGD",
    "BAR": "BRB",
    "BER": "BMU",
    "BIZ": "BLZ",
    "BRU": "BRN",
    "BUR": "BFA",
    "CAM": "KHM",
    "CAY": "CYM",
    "CGO": "COG",
    "CHA": "TCD",
    "CRC": "CRI",
    "ESA": "SLV",
    "GAM": "GMB",
    "GBS": "GNB",
    "GEQ": "GNQ",
    "GUM": "GUM",
    "HAI": "HTI",
    "HON": "HND",
    "ISV": "VIR",
    "IVB": "VGB",
    "KSA": "SAU",
    "KUW": "KWT",
    "LAT": "LVA",
    "LBA": "LBY",
    "LBN": "LBN",
    "LES": "LSO",
    "LIB": "LBN",
    "MAD": "MDG",
    "MAW": "MWI",
    "MDV": "MDV",
    "MON": "MCO",
    "MRI": "MUS",
    "MTN": "MRT",
    "MYA": "MMR",
    "NCA": "NIC",
    "NEP": "NPL",
    "NGR": "NGA",
    "NIG": "NER",
    "OMA": "OMN",
    "PAR": "PRY",
    "PLE": "PSE",
    "PNG": "PNG",
    "SAM": "WSM",
    "SEY": "SYC",
    "SKN": "KNA",
    "SOL": "SLB",
    "SRI": "LKA",
    "SUD": "SDN",
    "TAN": "TZA",
    "TGA": "TON",
    "TOG": "TGO",
    "UAE": "ARE",
    "URU": "URY",
    "VAN": "VUT",
    "VIE": "VNM",
    "VIN": "VCT",
    "YEM": "YEM",
    "ZIM": "ZWE",
}


def _safe_continent(code):
    if not isinstance(code, str) or not code:
        return "No country"
    iso3 = IOC_TO_ISO3.get(code, EXTRA_IOC_TO_ISO3.get(code, code))
    if iso3 is None:
        return "No country"
    try:
        return _iso3_to_continent(iso3)
    except (KeyError, ValueError):
        return "Other"


def _parse_disciplines(value):
    if not isinstance(value, str):
        return []
    try:
        result = ast.literal_eval(value)
        items = list(result) if isinstance(result, (list, tuple)) else [result]
        return [str(x) for x in items if x is not None]
    except (ValueError, SyntaxError):
        cleaned = value.strip("[]").replace("'", "").replace('"', "")
        parts = [p.strip() for p in cleaned.split(",")]
        return [p for p in parts if p and p.lower() not in ("nan", "none")]


def build_country_dataset():
    athletes = pd.read_csv(DATA_DIR / "athletes.csv")
    teams = pd.read_csv(DATA_DIR / "teams.csv")
    # teams.csv also lists 356 older line-ups (e.g. past swimming relays): keep the Paris teams
    teams = teams[teams["current"]]
    coaches = pd.read_csv(DATA_DIR / "coaches.csv")
    medals = pd.read_csv(DATA_DIR / "medals.csv")

    athletes["disc_list"] = athletes["disciplines"].map(_parse_disciplines)
    athletes["birth_date"] = pd.to_datetime(athletes["birth_date"], errors="coerce")
    athletes["age"] = (OPENING_CEREMONY - athletes["birth_date"]).dt.days / 365.25
    athletes.loc[~athletes["age"].between(10, 80), "age"] = np.nan

    res_files = sorted((DATA_DIR / "results").glob("*.csv"))
    entries = pd.concat(
        [
            pd.read_csv(
                f, usecols=["participant_country_code", "discipline_name", "event_name"]
            )
            for f in res_files
        ],
        ignore_index=True,
    ).dropna().drop_duplicates()
    event_counts = entries.groupby("participant_country_code").size().rename("num_events")

    rows = []
    for code, grp in athletes.groupby("country_code"):
        country_vals = grp["country"].dropna()
        country = str(country_vals.iloc[0]) if not country_vals.empty else str(code)
        sports = set(s for lst in grp["disc_list"] for s in lst)
        valid_ages = grp["age"].dropna()
        rows.append(
            {
                "country_code": str(code),
                "country": country,
                "continent": _safe_continent(str(code)),
                "num_athletes": int(len(grp)),
                "num_sports": int(len(sports)),
                "female_share": float((grp["gender"] == "Female").mean()),
                "mean_age": float(valid_ages.mean()) if not valid_ages.empty else 0.0,
                "std_age": float(valid_ages.std()) if len(valid_ages) > 1 else 0.0,
            }
        )

    df = pd.DataFrame(rows).set_index("country_code")
    team_counts = teams.groupby("country_code").size().rename("num_teams")
    coach_counts = coaches.groupby("country_code").size().rename("num_coaches")
    medal_counts = medals.groupby("country_code").size().rename("total_medals")
    gold_counts = (
        medals[medals["medal_type"] == "Gold Medal"]
        .groupby("country_code")
        .size()
        .rename("gold_medals")
    )

    df = df.join([event_counts, team_counts, coach_counts, medal_counts, gold_counts]).fillna(0)
    df = df.reset_index()

    int_cols = [
        "num_athletes",
        "num_sports",
        "num_events",
        "num_teams",
        "num_coaches",
        "total_medals",
        "gold_medals",
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)

    ordered_cols = [
        "country_code",
        "country",
        "continent",
        *FEATURES,
        "total_medals",
        "gold_medals",
    ]
    return df[ordered_cols].sort_values("country").reset_index(drop=True)


def load_country_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def load_country_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def predict_country_medals(model, row_dict):
    frame = pd.DataFrame([{col: float(row_dict[col]) for col in FEATURES}])[FEATURES]
    raw_pred = float(model.predict(frame)[0])
    clipped_pred = float(max(0.0, raw_pred))
    return clipped_pred, raw_pred


def explain_country_prediction(model, row_dict):
    scaler = model.named_steps["scaler"]
    reg = model.named_steps["model"]
    x_vec = np.array([float(row_dict[col]) for col in FEATURES], dtype=float)
    z = (x_vec - scaler.mean_) / scaler.scale_
    contributions = reg.coef_ * z
    base = float(reg.intercept_)
    raw_pred = float(base + contributions.sum())
    return contributions, base, raw_pred
