from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wine quality lab", page_icon="🍷", layout="wide")
FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]
LABELS = {
    "fixed acidity": "Fixed acidity (g/L)",
    "volatile acidity": "Volatile acidity (g/L)",
    "citric acid": "Citric acid (g/L)",
    "residual sugar": "Residual sugar (g/L)",
    "chlorides": "Chlorides (g/L)",
    "free sulfur dioxide": "Free sulfur dioxide (mg/L)",
    "total sulfur dioxide": "Total sulfur dioxide (mg/L)",
    "density": "Density (g/cm³)",
    "pH": "pH",
    "sulphates": "Sulphates (g/L)",
    "alcohol": "Alcohol (% vol)",
}

@st.cache_data
def load_data(wine_type):
    path = Path(__file__).resolve().parent / f"winequality-{wine_type.lower()}.csv"
    return pd.read_csv(path, sep=";")

@st.cache_resource
def train_model(wine_type):
    data = load_data(wine_type)
    x = data[FEATURES].to_numpy(dtype=float)
    y = data["quality"].to_numpy(dtype=float)
    indices = np.random.default_rng(42).permutation(len(y))
    split = int(len(y) * 0.8)
    train, test = indices[:split], indices[split:]
    center = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale == 0] = 1.0
    design = np.column_stack([np.ones(len(train)), (x[train] - center) / scale])
    # Small ridge penalty stabilizes correlated measurements.
    penalty = np.eye(design.shape[1]) * 1.0
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y[train])
    test_design = np.column_stack([np.ones(len(test)), (x[test] - center) / scale])
    estimates = np.clip(test_design @ coefficients, 0, 10)
    error = float(np.abs(y[test] - estimates).mean())
    return center, scale, coefficients, error



with st.sidebar:
    st.markdown("## 🍷 Wine quality lab")
    st.markdown("Explore red and white wine measurements and estimate sensory quality.")
    st.divider()
    st.markdown("### How to use")
    st.markdown("**1.** Choose a wine type.\n\n**2.** Enter laboratory measurements.\n\n**3.** Check the estimated score.")
    st.divider()
    st.markdown("### About the data")
    st.caption("The included datasets contain physicochemical measurements and quality ratings on a 0–10 scale.")
    st.markdown(":orange[Quality estimates cannot establish drinking safety.]")

hero_text, hero_art = st.columns([1.15, 1], vertical_alignment="center", gap="large")
with hero_text:
    st.markdown(":red-badge[WINE QUALITY LAB]")
    st.title("Wine quality predictor")
    st.markdown("Explore the chemistry of red and white wines and estimate their sensory quality.")
    st.caption("Based on the included wine quality datasets")
with hero_art:
    st.image(str(Path(__file__).resolve().parent / "wine-art.svg"), width="stretch",
             caption=None)

st.space("small")
st.markdown("## :material/science: Check a wine")
st.caption("Choose a wine type and replace the suggested values with your measured values.")
wine_type = st.selectbox("Wine type", ["Red", "White"])
data = load_data(wine_type)
st.caption("Suggested values are medians for the selected wine type. Hover over a field's help icon to see the dataset range.")

groups = [
    ("Acidity and sugar", ["fixed acidity", "volatile acidity", "citric acid", "residual sugar"]),
    ("Minerals and chemistry", ["chlorides", "free sulfur dioxide", "total sulfur dioxide", "pH", "sulphates"]),
    ("Physical properties", ["density", "alcohol"]),
]
with st.form(f"measurements_{wine_type}"):
    values = {}
    for title, fields in groups:
        st.markdown(f"### {title}")
        columns = st.columns(2)
        for index, feature in enumerate(fields):
            series = data[feature]
            precision = 5 if feature == "density" else 2
            with columns[index % 2]:
                values[feature] = st.number_input(
                    LABELS[feature], min_value=0.0,
                    max_value=14.0 if feature == "pH" else None,
                    value=float(round(series.median(), precision)),
                    step=0.00001 if feature == "density" else 0.01,
                    format=f"%.{precision}f",
                    help=f"Dataset range: {series.min():g}–{series.max():g}",
                )
    submitted = st.form_submit_button("Check wine quality", type="primary",
                                      width="stretch", icon=":material/analytics:")

if submitted:
    if values["free sulfur dioxide"] > values["total sulfur dioxide"]:
        st.error("Free sulfur dioxide cannot exceed total sulfur dioxide.")
        st.stop()
    outside = [LABELS[f] for f in FEATURES if not data[f].min() <= values[f] <= data[f].max()]
    if outside:
        st.warning("Some measurements are outside the training data range: " + ", ".join(outside))
    center, scale, coefficients, error = train_model(wine_type)
    sample = pd.DataFrame([values], columns=FEATURES)
    features = (sample.to_numpy(dtype=float)[0] - center) / scale
    prediction = float(np.clip(np.r_[1.0, features] @ coefficients, 0, 10))
    with st.container(border=True):
        st.markdown(":green-background[**PREDICTION READY**]")
        st.subheader(f"{wine_type} wine result")
        a, b = st.columns(2)
        a.metric("Estimated quality", f"{prediction:.1f} / 10")
        b.metric("Dataset average", f"{data['quality'].mean():.1f} / 10")
        st.progress(prediction / 10, text=f"Estimated score · {prediction:.1f} out of 10")
        st.caption(f"Held-out mean absolute error for {wine_type.lower()} wine was {error:.2f} points.")
        st.caption("This experimental estimate cannot determine whether wine is safe to drink.")

st.divider()
st.markdown("## :material/bar_chart: Compare red and white wines")
st.caption("These charts summarize the full included datasets.")
combined = pd.concat(
    [load_data(kind).assign(wine_type=kind) for kind in ("Red", "White")],
    ignore_index=True,
)
distribution = pd.crosstab(combined["quality"], combined["wine_type"], normalize="columns") * 100
distribution = distribution.reindex(columns=["Red", "White"])
averages = combined.groupby("wine_type")[["quality"]].mean().reindex(["Red", "White"])
averages.index.name = "Wine type"
chart_a, chart_b = st.columns([1.5, 1], gap="large")
with chart_a:
    with st.container(border=True):
        st.subheader("Quality distribution")
        st.caption("Percentage of each wine type at each quality score")
        st.bar_chart(distribution, color=["#A12D50", "#C59B45"],
                     x_label="Quality score", y_label="Samples (%)")
with chart_b:
    with st.container(border=True):
        st.subheader("Average quality")
        st.caption("Mean sensory rating out of 10")
        st.bar_chart(averages, color="#822842", y_label="Quality score")
        red, white = st.columns(2)
        red.metric("Red", f"{averages.loc['Red', 'quality']:.2f}")
        white.metric("White", f"{averages.loc['White', 'quality']:.2f}")

