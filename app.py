from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from pipeline import FEATURES, split, train

st.set_page_config(page_title="Fourth & Risk", layout="wide")
st.markdown("**NFL  /  DECISION LAB &nbsp; · &nbsp; 2021 — 2025**")
st.title("Fourth & Risk")
st.write("When do teams keep the offense on the field? Explore how position, distance and score shape fourth-down choices.")
path = Path("data/decisions.parquet")
if not path.exists():
    st.info("Run python pipeline.py from the project directory first.")
    st.stop()
df = pd.read_parquet(path)
left, right = st.columns(2)
season = left.selectbox("Season", sorted(df.season.unique(), reverse=True))
team = right.selectbox("Possession team", ["League"] + sorted(df.posteam.unique()))
subset = df[df.season == season]
if team != "League":
    subset = subset[subset.posteam == team]
if subset.empty:
    st.warning("No eligible decisions for that selection.")
    st.stop()
cols = st.columns(4)
for col, label, value in zip(cols, ['Decisions','Go rate','Punts','Field goal attempts'],
                             [f'{len(subset):,}', f'{subset.go.mean():.1%}',
                              sum(subset.action=='punt'), sum(subset.action=='field_goal')]):
    col.metric(label, value, border=True)
st.caption("Regular season and playoffs · Regulation only · Penalties and ambiguous actions excluded. Observed associations cannot identify motives.")
field, compare, models, explore = st.tabs(["Field map","Team comparisons","Model checks","Try a scenario"])
with field:
    st.subheader("How often do teams go for it?")
    matrix = subset.pivot_table(values='go', index='distance', columns='zone', aggfunc='mean').reindex(
        index=['1','2–3','4–6','7+'], columns=range(0,100,10))
    counts = subset.pivot_table(values='go', index='distance', columns='zone', aggfunc='size').reindex_like(matrix)
    matrix.columns = [f"{max(1,i)}–{i+9}" for i in matrix.columns]
    chart = px.imshow(matrix, text_auto='.0%', aspect='auto', zmin=0, zmax=1,
                      color_continuous_scale=['#122b44','#197e84','#5ad4ba','#ffeb95'],
                      labels=dict(x='Yards from opponent end zone', y='Yards to go', color='Go rate'))
    chart.update_traces(customdata=counts.to_numpy(), hovertemplate='%{z:.1%} · %{customdata} decisions<extra></extra>')
    st.plotly_chart(chart.update_layout(height=330, margin=dict(t=10)), theme=None)
    st.caption("Hover for sample sizes. Blank cells have no observations. Small groups can show extreme rates by chance.")
    st.dataframe(subset.groupby("situation").go.agg(["size","mean"]).rename(columns={"size":"Decisions","mean":"Go rate"}))
with compare:
    if season < 2024:
        st.info("Choose 2024 or 2025 for out-of-sample estimates.")
    else:
        name = 'validation' if season == 2024 else 'test'
        teams = pd.read_csv(f"results/{name}.csv").sort_values("gap", ascending=False)
        if team != 'League':
            teams = teams[teams.team == team]
        st.subheader("Observed minus expected go rate")
        st.caption("Boosted model · Rate units · 95% game bootstrap intervals · At least 30 decisions across 10 games. No adjustment for multiple comparisons.")
        st.plotly_chart(px.bar(teams, x='team', y='gap', error_y=teams.upper-teams.gap,
                               error_y_minus=teams.gap-teams.lower, hover_data=['n','games']))
        st.dataframe(teams, hide_index=True)
with models:
    st.subheader("League-wide forecasts from 2021–23 training data")
    period = st.radio("Evaluation period", ["2025 test","2024 validation"], horizontal=True).split()[1]
    metrics = pd.read_csv("results/metrics.csv")
    bins = pd.read_csv("results/calibration.csv")
    st.dataframe(metrics[metrics.split == period], hide_index=True)
    st.caption("Higher ROC-AUC and average precision indicate better ranking. Lower Brier is better. A calibrated forecast sits near the diagonal.")
    fig = px.line(bins[bins.split == period], x="predicted", y="actual", color="model", markers=True, hover_data=["n"])
    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line_dash="dot")
    st.plotly_chart(fig)
with explore:
    st.subheader("Would a team go for it?")
    st.caption("League model trained on 2021–23. This predicts behavior only. It cannot tell which action maximizes win probability.")
    position = st.slider("Yards to opponent end zone", 1, 99, 43)
    distance = st.slider("Yards needed", 1, 30, 2)
    seconds = st.slider("Seconds left in regulation", 0, 3600, 300)
    score = st.slider("Possession team's lead (negative when trailing)", -35, 35, -4)
    if distance > position:
        st.warning("Distance exceeds the goal line.")
    else:
        @st.cache_resource
        def estimator(training):
            return train(training)['boosted']

        row = pd.DataFrame([[position,distance,seconds,score]], columns=FEATURES)
        pred = estimator(split(df)['train']).predict_proba(row)[0,1]
        st.metric("Estimated go probability", f"{pred:.1%}")
        st.caption("Rare combinations may be outside the model’s experience.")
