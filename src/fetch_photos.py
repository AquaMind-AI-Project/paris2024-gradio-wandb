"""Build data/athlete_photos.csv: freely licensed photos for the athlete profile cards.

Run from the project root (about 15 minutes):   python -m src.fetch_photos

The Kaggle dataset has no pictures. Wikidata links Olympic athletes to photos on
Wikimedia Commons. An athlete is matched only when the birth date is identical AND at
least two parts of the name agree, and only if exactly one person fits. Only the file
name, author and licence are stored: the app shows the picture from Commons.
"""
import html
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.tab_athletes import ATHLETES, PHOTOS_FILE

AGENT = {"User-Agent": "olympics-student-project/1.0", "Accept": "application/json"}
SPECIAL = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
                         "ß": "ss", "ı": "i", "æ": "ae", "Æ": "Ae"})
# Olympedia id, Olympics.com id, or "participant in: Paris 2024"
QUERY = """SELECT ?p ?l ?img ?dob WHERE {{
  ?p wdt:P569 ?dob. hint:Prior hint:rangeSafe true.
  FILTER(?dob >= "{0}T00:00:00Z"^^xsd:dateTime && ?dob < "{1}T00:00:00Z"^^xsd:dateTime)
  ?p wdt:P18 ?img.
  {{ ?p wdt:P8286 [] }} UNION {{ ?p wdt:P5815 [] }} UNION {{ ?p wdt:P1344 wd:Q995653 }}
  OPTIONAL {{ ?p rdfs:label ?e. FILTER(lang(?e) = "en") }}
  OPTIONAL {{ ?p rdfs:label ?m. FILTER(lang(?m) = "mul") }}
  BIND(COALESCE(?e, ?m) AS ?l) }}"""


def _get(url, params, tries=5):
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers=AGENT)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=65) as answer:
                return json.load(answer)
        except (OSError, ValueError) as error:
            if attempt == tries - 1:
                raise
            wait = 5 * (attempt + 1)
            if isinstance(error, urllib.error.HTTPError):    # "too many requests": obey the server
                asked = error.headers.get("Retry-After", "")
                wait = max(wait, int(asked)) if asked.isdigit() else wait
            time.sleep(wait)


def _people(period):
    rows = _get("https://query.wikidata.org/sparql", {"query": QUERY.format(*period)})
    return [(r["p"]["value"].rsplit("/", 1)[1], r.get("l", {}).get("value", ""),
             r["img"]["value"], r["dob"]["value"][:10]) for r in rows["results"]["bindings"]]


def fetch_people():
    """(wikidata id, name, image url, birth date) of the Olympic athletes with a photo."""
    periods = [("1955-01-01", "1975-01-01"), ("1975-01-01", "1982-01-01")]
    for y in range(1982, 2013):
        periods += [(f"{y}-01-01", f"{y}-07-01"), (f"{y}-07-01", f"{y + 1}-01-01")]
    with ThreadPoolExecutor(4) as pool:          # Wikidata allows 5 queries at a time
        return [row for rows in pool.map(_people, periods) for row in rows]


def _name_parts(name):
    text = unicodedata.normalize("NFKD", name.translate(SPECIAL))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return frozenset(re.findall(r"[a-z]+", text))


def match(people):
    """{athlete code: Commons file name}"""
    by_birth = {}
    for person, name, image, born in people:
        file = urllib.parse.unquote(image.rsplit("/", 1)[1]).replace("_", " ")
        by_birth.setdefault(born, {}).setdefault(person, (_name_parts(name), file))
    found = {}
    for a in ATHLETES.dropna(subset=["birth_date"]).itertuples():
        same_day = by_birth.get(a.birth_date.strftime("%Y-%m-%d"), {}).values()
        parts = _name_parts(a.name)
        files = [file for other, file in same_day if len(parts & other) >= 2]
        if len(files) == 1:
            found[int(a.code)] = files[0]
    return found


def _plain(value, limit=80):
    text = html.unescape(re.sub(r"<[^>]+>", " ", value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def fetch_licences(files):
    """{file name: (author, licence)}; files missing from Commons are left out."""
    files, result = sorted(set(files)), {}
    for i in range(0, len(files), 50):
        batch = files[i:i + 50]
        time.sleep(1)                            # one request at a time, without hurry
        answer = _get("https://commons.wikimedia.org/w/api.php", {
            "action": "query", "format": "json", "formatversion": 2, "prop": "imageinfo",
            "iiprop": "extmetadata", "iiextmetadatafilter": "Artist|LicenseShortName",
            "titles": "|".join(f"File:{f}" for f in batch)})
        for page in answer["query"]["pages"]:
            if page.get("imageinfo"):
                meta = page["imageinfo"][0].get("extmetadata", {})
                result[page["title"].removeprefix("File:")] = (
                    _plain(meta.get("Artist", {}).get("value")) or "unknown author",
                    _plain(meta.get("LicenseShortName", {}).get("value")))
    return result


def build(people):
    found = match(people)
    uses = Counter(found.values())          # a file shared by two athletes is a group picture
    found = {code: file for code, file in found.items() if uses[file] == 1}
    licences = fetch_licences(found.values())
    rows = [(code, file, *licences[file]) for code, file in sorted(found.items())
            if licences.get(file, ("", ""))[1]]          # no known licence: not used
    pd.DataFrame(rows, columns=["code", "file", "author", "license"]).to_csv(PHOTOS_FILE, index=False)
    print(f"{len(rows)} photos for {len(ATHLETES)} athletes -> {PHOTOS_FILE}")


if __name__ == "__main__":
    build(fetch_people())
