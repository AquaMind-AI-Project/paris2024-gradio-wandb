import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_medals
from src.tab_ai import build_ai_tab
from src.tab_arena import build_arena_tab
from src.tab_athletes import ATHLETES, build_athletes_tab, filter_athletes
from src.tab_country_ai import build_country_ai_tab
try:
    import spaces

    @spaces.GPU
    def _zerogpu_stub():
        return None
except ImportError:
    pass  # running on your own computer

medals = load_medals()

# every delegation, not only the ones that won a medal
COUNTRIES = sorted(set(ATHLETES["country"].dropna()) | set(medals["country"].dropna()))
SPORTS = sorted(medals["discipline"].dropna().unique())
MEDAL_TYPES = sorted(medals["medal_type"].dropna().unique())
MEDAL_COLORS = {"Gold Medal": "#FFD700", "Silver Medal": "#C0C0C0", "Bronze Medal": "#CD7F32"}


def filter_medals(countries, sports, medal_types):
    """Empty selection = no filter on that dimension."""
    df = medals
    if countries:
        df = df[df["country"].isin(countries)]
    if sports:
        df = df[df["discipline"].isin(sports)]
    if medal_types:
        df = df[df["medal_type"].isin(medal_types)]
    return df


def empty_fig(title="No data for this selection"):
    fig = go.Figure()
    fig.update_layout(title=title)
    return fig


def count_events(df):
    """Names such as "Men's Team" exist in several sports, so count sport + event pairs."""
    return len(df[["discipline", "event"]].drop_duplicates())


def update_overview(countries, sports, medal_types):
    df = filter_medals(countries, sports, medal_types)
    n_athletes = len(filter_athletes(countries, sports, medal_types))
    if df.empty:
        return n_athletes, 0, 0, 0, 0, empty_fig(), empty_fig()

    donut = px.pie(df, names="medal_type", hole=0.45, title="Medal distribution",
                   color="medal_type", color_discrete_map=MEDAL_COLORS)
    top10 = (df.groupby("country").size().reset_index(name="medals")
             .sort_values("medals", ascending=False).head(10))
    bar = px.bar(top10, x="country", y="medals", title="Top 10 countries")
    return (n_athletes, len(df), df["country"].nunique(), df["discipline"].nunique(),
            count_events(df), donut, bar)


def update_global(countries, sports, medal_types):
    df = filter_medals(countries, sports, medal_types)
    if df.empty:
        return empty_fig(), empty_fig(), empty_fig()

    # 1. Map (medals without a country, e.g. AIN/EOR, cannot be placed)
    by_country = (df.dropna(subset=["iso3"]).groupby(["country", "iso3"])
                  .size().reset_index(name="medals"))
    world = px.choropleth(by_country, locations="iso3", color="medals",
                          hover_name="country", title="Medals by country")

    # 2. Hierarchy: continent > country > sport > medal type
    hier = (df.groupby(["continent", "country", "discipline", "medal_type"])
            .size().reset_index(name="medals"))
    sun = px.sunburst(hier, path=["continent", "country", "discipline", "medal_type"],
                      values="medals", title="Medal hierarchy")

    # 3. Grouped bars: gold/silver/bronze for the top 10 countries
    top = df.groupby("country").size().nlargest(10).index
    g = (df[df["country"].isin(top)].groupby(["country", "medal_type"])
         .size().reset_index(name="medals"))
    grouped = px.bar(
        g,
        x="country",
        y="medals",
        color="medal_type",
        barmode="group",
        color_discrete_map=MEDAL_COLORS,
        category_orders={
            "country": list(top),
            "medal_type": ["Gold Medal", "Silver Medal", "Bronze Medal"],
        },
        title="Medals by type, top 10",
    )
    return world, sun, grouped


with gr.Blocks(title="Paris 2024 Olympic Analytics & AI") as demo:
    gr.Markdown("# 🏅 Paris 2024 Olympic Analytics & AI")

    with gr.Row():
        f_country = gr.Dropdown(COUNTRIES, multiselect=True, label="Country")
        f_sport = gr.Dropdown(SPORTS, multiselect=True, label="Sport")
        f_medal = gr.CheckboxGroup(MEDAL_TYPES, value=MEDAL_TYPES, label="Medal type")
    filters = [f_country, f_sport, f_medal]

    with gr.Tab("Overview"):
        with gr.Row():
            k_medals = gr.Number(label="Medals")
            k_athletes = gr.Number(label="Athletes")
            k_countries = gr.Number(label="Countries with medals")
            k_sports = gr.Number(label="Sports")
            k_events = gr.Number(label="Events")
        with gr.Row():
            donut_plot = gr.Plot()
            bar_plot = gr.Plot()

    with gr.Tab("Global Analysis"):
        map_plot = gr.Plot()
        with gr.Row():
            sun_plot = gr.Plot()
            grouped_plot = gr.Plot()

    with gr.Tab("Athletes"):
        build_athletes_tab(filters)
    with gr.Tab("Competition Arena"):
        build_arena_tab(filters)
    with gr.Tab("AI Prediction"):
        build_ai_tab()
    with gr.Tab("Country Medal Predictor"):
        build_country_ai_tab()

    overview_out = [k_athletes, k_medals, k_countries, k_sports, k_events, donut_plot, bar_plot]
    global_out = [map_plot, sun_plot, grouped_plot]
    for f in filters:
        f.change(update_overview, filters, overview_out)
        f.change(update_global, filters, global_out)
    demo.load(update_overview, filters, overview_out)
    demo.load(update_global, filters, global_out)

if __name__ == "__main__":
    demo.launch()
