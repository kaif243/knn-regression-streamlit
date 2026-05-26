import streamlit as st
import plotly.express as px
from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="KNN Regression",
    layout="wide"
)

st.title("House Price Prediction using KNN Regression")

# Sidebar
st.sidebar.header("Hyperparameters")

k = st.sidebar.slider("Number of Neighbors", 1, 20, 5)

metric = st.sidebar.selectbox(
    "Distance Metric",
    ["euclidean", "manhattan", "minkowski"]
)

weights = st.sidebar.selectbox(
    "Weights",
    ["uniform", "distance"]
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)

# Load Data
X_train, X_test, y_train, y_test = load_data(test_size)

# Train
model, y_pred, mse, r2 = train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    k,
    metric,
    weights
)

# Metrics
st.subheader("Model Performance")
st.success(f"Mean Squared Error: {mse:.2f}")
st.success(f"R² Score: {r2:.4f}")

# Actual vs Predicted
fig = px.scatter(
    x=y_test,
    y=y_pred,
    labels={
        "x": "Actual Prices",
        "y": "Predicted Prices"
    },
    title="Actual vs Predicted"
)

st.plotly_chart(fig)

# K vs R²
scores = []

for i in range(1, 21):
    _, _, _, score = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        i,
        metric,
        weights
    )
    scores.append(score)

fig2 = px.line(
    x=list(range(1, 21)),
    y=scores,
    title="K vs R² Score"
)

st.plotly_chart(fig2)