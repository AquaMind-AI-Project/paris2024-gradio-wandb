"""Tab 4: Competition Arena (schedule timelines + venue map).

Needs two small files in the data/ folder (next to data/raw/):
  - venues_coords.csv : latitude/longitude of every venue
  - venue_aliases.csv : schedules.csv venue name -> venues.csv venue name
app.py only calls build_arena_tab(filters).
"""
import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import DATA_DIR, load_medals
from src.tab_athletes import ALL_MEDAL_TYPES, ATHLETES

COORDS_FILE = DATA_DIR.parent / "venues_coords.csv"
ALIASES_FILE = DATA_DIR.parent / "venue_aliases.csv"

MAP_VIEWS = {
    "Paris area": {"center": {"lat": 48.86, "lon": 2.35}, "zoom": 9.3},
    "All of France": {"center": {"lat": 46.6, "lon": 2.5}, "zoom": 4.6},
    "Including Tahiti": {"center": {"lat": 15.0, "lon": -70.0}, "zoom": 1.0},
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _load():
    for f in (COORDS_FILE, ALIASES_FILE):
        if not f.exists():
            raise FileNotFoundError(
                f"Missing {f.name}. Put it in the data/ folder (next to data/raw/)."
            )

    schedules = pd.read_csv(DATA_DIR / "schedules.csv")
    aliases = pd.read_csv(ALIASES_FILE)
    coords = pd.read_csv(COORDS_FILE)

    # All times are converted to Paris time (naive datetimes, easy to plot)
    for col in ("start_date", "end_date"):
        schedules[col] = (pd.to_datetime(schedules[col], utc=True)
                          .dt.tz_convert("Europe/Paris").dt.tz_localize(None))
    schedules = schedules.dropna(subset=["start_date", "end_date", "venue"]).copy()

    # Same venue, two spellings in the two files: use the venues.csv spelling
    schedules["venue_clean"] = schedules["venue"].replace(
        dict(zip(aliases["schedule_venue"], aliases["venue"])))
    schedules["session_day"] = schedules["start_date"].dt.strftime("%Y-%m-%d")

    # Warnings in the terminal (they never stop the app)
    unknown = sorted(set(schedules["venue_clean"]) - set(coords["venue"]))
    if unknown:
        print("[Competition Arena] venues without coordinates (not drawn):", unknown)
    medal_sports = set(load_medals()["discipline"].dropna())
    missing = sorted(medal_sports - set(schedules["discipline"].dropna()))
    if missing:
        print("[Competition Arena] sports in medals.csv with no sessions "
              "(different name in schedules.csv?):", missing)
    return schedules, coords


def _load_entries():
    """Which country entered which event: one row per (country, discipline, event)."""
    cols = {"participant_country": "country", "discipline_name": "discipline",
            "event_name": "event"}
    files = sorted((DATA_DIR / "results").glob("*.csv"))
    entries = pd.concat([pd.read_csv(f, usecols=list(cols)) for f in files]).rename(columns=cols)
    # same country, cut differently in the two files
    entries["country"] = entries["country"].replace("Centr Afric Rep", "Centr Afric Re")

    # The gymnastics qualification covers all apparatus: its sessions are called "Men" and
    # "Women", names that the results files do not use. Take these entries from the athletes.
    gym = ATHLETES[ATHLETES["disciplines_list"].map(lambda d: "Artistic Gymnastics" in d)]
    gym = pd.DataFrame({"country": gym["country"], "discipline": "Artistic Gymnastics",
                        "event": gym["gender"].map({"Male": "Men", "Female": "Women"})})
    return pd.concat([entries, gym]).dropna().drop_duplicates()


SCHEDULES, COORDS = _load()
ENTRIES = _load_entries()
MEDALS = load_medals()
DAYS = sorted(SCHEDULES["session_day"].unique())
DAY_CHOICES = [(pd.Timestamp(d).strftime("%a %d %b"), d) for d in DAYS]
BUSIEST_DAY = SCHEDULES["session_day"].value_counts().idxmax()


# --------------------------------------------------------------------------
# Filter + charts
# --------------------------------------------------------------------------
def filter_sessions(countries, sports, medal_types):
    """Empty selection = no filter on that dimension.

    A session has no country and no medal type, so these two filters go through its event:
      - country: events that at least one selected country entered,
      - medal type (when it is a real restriction): events where such a medal was won,
        by a selected country if there is one.
    """
    df = SCHEDULES
    if sports:
        df = df[df["discipline"].isin(sports)]
    if medal_types and set(medal_types) != ALL_MEDAL_TYPES:
        events = MEDALS[MEDALS["medal_type"].isin(medal_types)]
    elif countries:
        events = ENTRIES
    else:
        return df
    if countries:
        events = events[events["country"].isin(countries)]
    keys = pd.MultiIndex.from_frame(events[["discipline", "event"]].drop_duplicates())
    return df[pd.MultiIndex.from_frame(df[["discipline", "event"]]).isin(keys)]


def _empty_fig(title="No data for this selection"):
    fig = go.Figure()
    fig.update_layout(title=title)
    return fig


def sport_timeline(df):
    """One bar per sport: from its first session to its last one."""
    if df.empty:
        return _empty_fig()
    g = (df.groupby("discipline")
         .agg(start=("start_date", "min"), end=("end_date", "max"),
              sessions=("discipline", "size"))
         .reset_index().sort_values("start"))
    fig = px.timeline(g, x_start="start", x_end="end", y="discipline",
                      hover_data={"sessions": True},
                      title="First to last session of each sport (Paris time)")
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(height=max(400, 22 * len(g) + 120), showlegend=False)
    return fig


def day_timeline(df, day):
    """Gantt of one day: one row per venue, one bar per session."""
    d = df[df["session_day"] == day].sort_values("start_date")
    if d.empty:
        return _empty_fig("No session on this day for this selection")
    fig = px.timeline(d, x_start="start_date", x_end="end_date", y="venue_clean",
                      color="discipline", text="discipline", hover_name="discipline",
                      hover_data={"phase": True, "event": True, "gender": True,
                                  "venue_clean": False, "discipline": False},
                      title=f"Sessions on {pd.Timestamp(day).strftime('%A %d %B %Y')} (Paris time)")
    fig.update_traces(textposition="inside", insidetextanchor="start", opacity=0.85)
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(tickformat="%H:%M", title="")
    fig.update_layout(showlegend=False,
                      height=max(350, 30 * d["venue_clean"].nunique() + 140))
    return fig


def venue_map(df, view):
    """Venues as points; size = number of sessions."""
    if df.empty:
        return _empty_fig()
    s = (df.groupby("venue_clean")
         .agg(sessions=("venue_clean", "size"),
              sports=("discipline", lambda x: ", ".join(sorted(set(x)))[:150]))
         .reset_index().rename(columns={"venue_clean": "venue"}))
    m = s.merge(COORDS, on="venue", how="inner")  # venues without coordinates are skipped
    if m.empty:
        return _empty_fig("No venue with coordinates for this selection")
    fig = px.scatter_map(m, lat="latitude", lon="longitude", size="sessions", color="area",
                         hover_name="venue",
                         hover_data={"sessions": True, "sports": True, "confidence": True,
                                     "latitude": False, "longitude": False, "area": False},
                         size_max=28, title="Venues (bubble size = number of sessions)")
    v = MAP_VIEWS[view]
    fig.update_layout(map_style="open-street-map", map_center=v["center"],
                      map_zoom=v["zoom"], height=600, margin=dict(l=0, r=0, t=50, b=0))
    return fig


def count_text(df):
    return (f"**{len(df):,}** sessions · **{df['venue_clean'].nunique()}** venues · "
            f"**{df['discipline'].nunique()}** sports")


def refresh(countries, sports, medal_types, day, view):
    df = filter_sessions(countries, sports, medal_types)
    return count_text(df), sport_timeline(df), day_timeline(df, day), venue_map(df, view)


# --------------------------------------------------------------------------
# The tab itself
# --------------------------------------------------------------------------
def build_arena_tab(filters):
    """Call this inside `with gr.Tab("Competition Arena"):`.

    filters = [country_dropdown, sport_dropdown, medal_checkboxgroup]
    """
    start = refresh([], [], [], BUSIEST_DAY, "Paris area")

    gr.Markdown("**Country** keeps the events that country entered, and **Medal type** the events "
                "where it was won. All sessions of those events are shown, in Paris time.")
    count_md = gr.Markdown(start[0])
    timeline_plot = gr.Plot(start[1])
    with gr.Row():
        day_dd = gr.Dropdown(DAY_CHOICES, value=BUSIEST_DAY, label="Day (default: busiest day)")
        view_radio = gr.Radio(list(MAP_VIEWS), value="Paris area", label="Map view")
    day_plot = gr.Plot(start[2])
    map_plot = gr.Plot(start[3])

    inputs = filters + [day_dd, view_radio]
    outputs = [count_md, timeline_plot, day_plot, map_plot]
    for comp in inputs:
        comp.change(refresh, inputs, outputs)
