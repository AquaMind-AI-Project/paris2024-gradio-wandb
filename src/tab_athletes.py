"""Tab 3: Athletes (profile card, age distribution, gender distribution).

Everything for this tab lives in this file, so it can be edited without
touching the other tabs. app.py only calls build_athletes_tab(filters).
"""
import ast
import html
import re
from urllib.parse import quote

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import DATA_DIR

OPENING_CEREMONY = pd.Timestamp("2024-07-26")  # age is computed at this date
ONLY_REGULAR_ATHLETES = False  # team decision: True removes the 189 reserve athletes
MAX_RESULTS = 50
MEDAL_ICONS = {"Gold Medal": "🥇", "Silver Medal": "🥈", "Bronze Medal": "🥉"}
NOT_AVAILABLE = "Not available"
PHOTOS_FILE = DATA_DIR.parent / "athlete_photos.csv"  # built by src/fetch_photos.py
COMMONS = "https://commons.wikimedia.org/wiki/"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _parse_disciplines(value):
    """The column stores text like "['Wrestling']": turn it into a real list.

    A few rows have no quotes ("[Athletics]"); those are read by the fallback.
    """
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


def _load():
    athletes = pd.read_csv(DATA_DIR / "athletes.csv")
    if ONLY_REGULAR_ATHLETES:
        athletes = athletes[athletes["function"] == "Athlete"].copy()

    # 0 means "unknown" in this dataset, so it becomes a real missing value
    athletes["height"] = athletes["height"].replace(0, np.nan)
    athletes["weight"] = athletes["weight"].replace(0, np.nan)

    athletes["birth_date"] = pd.to_datetime(athletes["birth_date"], errors="coerce")
    athletes["age"] = (OPENING_CEREMONY - athletes["birth_date"]).dt.days / 365.25
    athletes.loc[~athletes["age"].between(10, 80), "age"] = np.nan  # impossible ages

    athletes["disciplines_list"] = athletes["disciplines"].map(_parse_disciplines)

    medallists = pd.read_csv(DATA_DIR / "medallists.csv")
    medallists = medallists.dropna(subset=["code_athlete"]).copy()
    medallists["code_athlete"] = medallists["code_athlete"].astype(int)
    return athletes, medallists


ATHLETES, MEDALLISTS = _load()
ALL_MEDAL_TYPES = set(MEDALLISTS["medal_type"].dropna().unique())
PHOTOS = (pd.read_csv(PHOTOS_FILE).fillna("").set_index("code").to_dict("index")
          if PHOTOS_FILE.exists() else {})
MEDAL_COUNTS = (MEDALLISTS.groupby(["code_athlete", "medal_type"]).size()
                .unstack(fill_value=0))


# --------------------------------------------------------------------------
# Filters (same three global filters as the other tabs)
# --------------------------------------------------------------------------
def filter_athletes(countries, sports, medal_types):
    """Empty selection = no filter on that dimension."""
    df = ATHLETES
    if countries:
        df = df[df["country"].isin(countries)]
    if sports:
        wanted = set(sports)
        df = df[df["disciplines_list"].map(lambda sp: bool(wanted.intersection(sp)))]
    # Medal filter: only when the selection is a real restriction
    if medal_types and set(medal_types) != ALL_MEDAL_TYPES:
        codes = MEDALLISTS.loc[MEDALLISTS["medal_type"].isin(medal_types), "code_athlete"]
        df = df[df["code"].isin(set(codes))]
    return df


def search_choices(df, query):
    """(label, value) pairs for the dropdown: at most MAX_RESULTS athletes."""
    if query:
        df = df[df["name"].str.contains(query.strip(), case=False, na=False, regex=False)]
    df = df.sort_values("name").head(MAX_RESULTS)
    return [(f"{n} ({c})", int(code)) for n, c, code in zip(df["name"], df["country"], df["code"])]


# --------------------------------------------------------------------------
# Profile card
# --------------------------------------------------------------------------
def _clean_text(value):
    """Coach text contains HTML like <br>: turn it into plain text."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = re.sub(r"<br\s*/?>", " · ", value, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip(" ·\n\t") or None


def _photo(code, initials):
    """(round picture, credit line). The initials stay behind it if there is no photo."""
    photo = PHOTOS.get(code)
    img = credit = ""
    if photo:
        name = quote(photo["file"].replace(" ", "_"))
        img = (f"<img src='{COMMONS}Special:FilePath/{name}?width=250' alt='' "
               "style='position:absolute;inset:0;width:100%;height:100%;margin:0;"
               "object-fit:cover;object-position:top'>")
        source = ", ".join(html.escape(p) for p in (photo["author"], photo["license"]) if p)
        credit = (f"<div style='font-size:11px;opacity:.7;margin-top:8px'>Photo: {source}, "
                  f"<a href='{COMMONS}File:{name}' target='_blank' rel='noopener noreferrer'>"
                  "Wikimedia Commons</a></div>")
    circle = ("<div style='position:relative;overflow:hidden;flex:none;width:96px;height:96px;"
              "border-radius:50%;background:#f97316;color:white;display:flex;align-items:center;"
              f"justify-content:center;font-size:32px;font-weight:700'>{html.escape(initials)}{img}</div>")
    return circle, credit


def make_card(code):
    if code is None:
        return "<p>No athlete selected.</p>"
    rows = ATHLETES[ATHLETES["code"] == code]
    if rows.empty:
        return "<p>No athlete selected.</p>"
    r = rows.iloc[0]

    esc = lambda x: html.escape(str(x))
    na = lambda x: x if x else NOT_AVAILABLE

    initials = "".join(w[0] for w in str(r["name"]).replace(",", " ").split()[:2]).upper()
    picture, credit = _photo(code, initials)
    sports = ", ".join(r["disciplines_list"])
    age = str(int(r["age"])) if pd.notna(r["age"]) else None  # completed years, not rounded
    born = r["birth_date"].strftime("%d %b %Y") if pd.notna(r["birth_date"]) else None
    height = f"{r['height']:.0f} cm" if pd.notna(r["height"]) else None
    weight = f"{r['weight']:.0f} kg" if pd.notna(r["weight"]) else None
    coach = _clean_text(r.get("coach"))

    medals = None
    if code in MEDAL_COUNTS.index:
        counts = MEDAL_COUNTS.loc[code]
        medals = "  ".join(f"{MEDAL_ICONS.get(t, t)} {n}" for t, n in counts.items() if n > 0)

    fields = [
        ("Country (NOC)", r["country"]),
        ("Sport", na(sports)),
        ("Gender", na(r["gender"] if pd.notna(r["gender"]) else None)),
        ("Age", na(age)),
        ("Born", na(born)),
        ("Height", na(height)),
        ("Weight", na(weight)),
        ("Coach", na(coach)),
        ("Medals", medals or "No medal"),
    ]
    lines = "".join(
        f"<div style='display:flex;gap:12px;padding:6px 0;border-bottom:1px solid rgba(128,128,128,.25)'>"
        f"<div style='min-width:110px;opacity:.7'>{esc(k)}</div><div>{esc(v)}</div></div>"
        for k, v in fields
    )
    return (
        "<div style='padding:16px;border-radius:12px;background:rgba(128,128,128,.12)'>"
        "<div style='display:flex;align-items:center;gap:16px;margin-bottom:12px'>"
        f"{picture}"
        f"<div style='font-size:20px;font-weight:700'>{esc(r['name'])}</div></div>"
        f"{lines}{credit}</div>"
    )


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def _empty_fig(title="No data for this selection"):
    fig = go.Figure()
    fig.update_layout(title=title)
    return fig


def age_figure(df):
    data = df.dropna(subset=["age", "gender"])
    if data.empty:
        return _empty_fig()
    return px.violin(data, x="gender", y="age", color="gender", box=True, points=False,
                     title="Age distribution by gender (at the opening ceremony)",
                     labels={"age": "Age (years)", "gender": ""})


def gender_figure(df):
    data = df.dropna(subset=["gender"])
    if data.empty:
        return _empty_fig()
    return px.pie(data, names="gender", hole=0.45, title="Gender distribution")


def count_text(df):
    return f"**{len(df):,}** athletes match the current filters."


# --------------------------------------------------------------------------
# The tab itself
# --------------------------------------------------------------------------
def build_athletes_tab(filters):
    """Call this inside `with gr.Tab("Athletes"):`.

    filters = [country_dropdown, sport_dropdown, medal_checkboxgroup]
    """
    start_df = filter_athletes([], [], ALL_MEDAL_TYPES)
    start_choices = search_choices(start_df, "")
    start_code = start_choices[0][1] if start_choices else None

    count_md = gr.Markdown(count_text(start_df))
    with gr.Row():
        with gr.Column(scale=1):
            search = gr.Textbox(label="Search an athlete by name", placeholder="e.g. BILES")
            picker = gr.Dropdown(choices=start_choices, value=start_code,
                                 label=f"Results (max {MAX_RESULTS})")
            card = gr.HTML(make_card(start_code))
        with gr.Column(scale=2):
            age_plot = gr.Plot(age_figure(start_df))
            gender_plot = gr.Plot(gender_figure(start_df))

    def refresh_picker(countries, sports, medal_types, query):
        df = filter_athletes(countries, sports, medal_types)
        choices = search_choices(df, query)
        code = choices[0][1] if choices else None
        return gr.update(choices=choices, value=code), make_card(code)

    def refresh_charts(countries, sports, medal_types):
        df = filter_athletes(countries, sports, medal_types)
        return count_text(df), age_figure(df), gender_figure(df)

    for f in filters:
        f.change(refresh_picker, filters + [search], [picker, card])
        f.change(refresh_charts, filters, [count_md, age_plot, gender_plot])
    search.change(refresh_picker, filters + [search], [picker, card])
    # input, not change: while someone types a name, a change event can arrive with an
    # athlete who is no longer in the list, and Gradio then shows an error.
    picker.input(make_card, picker, card)
