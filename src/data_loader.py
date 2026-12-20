from pathlib import Path

import pandas as pd
import pycountry_convert as pc

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Olympic (IOC) codes that differ from ISO-3. Verified against country names.
# WARNING: BRN is Bahrain in the IOC system but Brunei in ISO-3.
IOC_TO_ISO3 = {
    "ALG": "DZA", "BOT": "BWA", "BUL": "BGR", "CHI": "CHL", "CRO": "HRV",
    "DEN": "DNK", "FIJ": "FJI", "GER": "DEU", "GRE": "GRC", "GRN": "GRD",
    "GUA": "GTM", "INA": "IDN", "IRI": "IRN", "MAS": "MYS", "MGL": "MNG",
    "NED": "NLD", "PHI": "PHL", "POR": "PRT", "PUR": "PRI", "RSA": "ZAF",
    "SLO": "SVN", "SUI": "CHE", "TPE": "TWN", "ZAM": "ZMB",
    "BRN": "BHR", "KOS": "XKX",
    "AIN": None,  # Individual Neutral Athletes: no country
    "EOR": None,  # Refugee Olympic Team: no country
}

CONTINENT_NAMES = {
    "AF": "Africa", "AS": "Asia", "EU": "Europe",
    "NA": "North America", "SA": "South America", "OC": "Oceania",
}


def _iso3_to_continent(iso3):
    if iso3 is None or pd.isna(iso3):
        return "No country"
    if iso3 == "XKX":  # Kosovo is unknown to the library
        return "Europe"
    alpha2 = pc.country_alpha3_to_country_alpha2(iso3)
    return CONTINENT_NAMES[pc.country_alpha2_to_continent_code(alpha2)]


def load_medals():
    """medals.csv + iso3 + continent. One row = one medal (1,044 rows)."""
    medals = pd.read_csv(DATA_DIR / "medals.csv")
    medals["iso3"] = medals["country_code"].map(lambda c: IOC_TO_ISO3.get(c, c))
    medals["continent"] = medals["iso3"].map(_iso3_to_continent)
    return medals
