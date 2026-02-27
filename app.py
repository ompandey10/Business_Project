import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Taxi Demand & Revenue Dashboard",
    layout="wide"
)

st.title("🚖 Taxi Demand Elasticity & Revenue Prediction Dashboard")

st.markdown("""
### 📌 Project Overview
This project analyzes taxi trip data to understand demand patterns, revenue trends, 
and trip segmentation. A Linear Regression model is used to predict total fare revenue 
based on trip characteristics.

The goal is to connect data analysis with economic concepts such as demand behavior 
and revenue optimization.
""")

# -------------------------------
# LOAD DATA & MODEL
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_taxi_data.csv")

df = load_data()
model = pickle.load(open("model.pkl", "rb"))

# -------------------------------
# KPI SECTION
# -------------------------------
st.header("📈 Key Performance Indicators")

col1, col2, col3 = st.columns(3)

col1.metric("Total Trips Analyzed", f"{len(df):,}")
col2.metric("Average Revenue per Trip", f"${df['total_amount'].mean():.2f}")
col3.metric("Average Trip Distance", f"{df['trip_distance'].mean():.2f} km")

st.markdown("""
These KPIs provide a high-level overview of taxi operations, helping understand 
overall business performance.
""")

st.markdown("---")

# -------------------------------
# DEMAND & REVENUE ANALYSIS
# -------------------------------
st.header("📊 Demand & Revenue Analysis")

st.markdown("""
This section analyzes how taxi demand and revenue vary throughout the day.
Understanding hourly patterns helps companies optimize pricing and fleet allocation.
""")

col1, col2 = st.columns(2)

# Trips per hour
trips_per_hour = df["hour"].value_counts().sort_index()
fig1 = px.line(
    x=trips_per_hour.index,
    y=trips_per_hour.values,
    labels={"x": "Hour of Day", "y": "Number of Trips"},
    title="Taxi Demand per Hour"
)
col1.plotly_chart(fig1, use_container_width=True)

col1.markdown("""
**What this graph shows:**  
This graph represents the number of taxi trips taken during each hour of the day.  
Peaks in the graph indicate high-demand hours, typically during commuting times.
""")

# Revenue per hour
revenue_per_hour = df.groupby("hour")["total_amount"].sum()
fig2 = px.line(
    x=revenue_per_hour.index,
    y=revenue_per_hour.values,
    labels={"x": "Hour of Day", "y": "Total Revenue"},
    title="Revenue per Hour"
)
col2.plotly_chart(fig2, use_container_width=True)

col2.markdown("""
**What this graph shows:**  
This graph displays total revenue generated during each hour.  
It helps determine whether higher demand directly translates into higher earnings.
""")

st.markdown("---")

# -------------------------------
# CLUSTERING SECTION
# -------------------------------
st.header("📍 Trip Segmentation Using K-Means Clustering")

st.markdown("""
K-Means clustering is applied to group trips based on trip distance and fare amount.  
This helps identify different trip categories and revenue segments.
""")

X = df[["trip_distance", "fare_amount"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

fig3 = px.scatter(
    df,
    x="trip_distance",
    y="fare_amount",
    color=df["cluster"].astype(str),
    title="Trip Distance vs Fare (Cluster Segmentation)",
    opacity=0.5
)

st.plotly_chart(fig3, use_container_width=True)

st.markdown("""
**What this graph shows:**  
Each point represents a taxi trip.  
The colors represent different clusters:
- Short, low-fare trips  
- Medium-distance trips  
- Long, high-revenue trips  

This segmentation helps taxi companies focus on high-revenue segments.
""")

st.markdown("---")

# -------------------------------
# PREDICTION SECTION
# -------------------------------
st.header("💰 Revenue Prediction Using Linear Regression")

st.markdown("""
The Linear Regression model predicts total fare revenue based on:
- Trip Distance  
- Passenger Count  
- Hour of Day  

This allows estimation of expected revenue before trip completion.
""")

st.sidebar.header("Enter Trip Details")

trip_distance = st.sidebar.slider("Trip Distance (km)", 0.1, 50.0, 5.0)
passenger_count = st.sidebar.number_input("Passenger Count", 1, 6, 1)
hour = st.sidebar.slider("Hour of Day", 0, 23, 12)

if st.sidebar.button("Predict Revenue"):
    input_data = np.array([[trip_distance, passenger_count, hour]])
    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Total Revenue: ${prediction:.2f}")

st.markdown("""
**What this section does:**  
Users can input trip details, and the trained model predicts the estimated total fare.  
This demonstrates practical application of Machine Learning in revenue forecasting.
""")

st.markdown("---")

# -------------------------------
# MODEL PERFORMANCE
# -------------------------------
st.header("📉 Model Performance Evaluation")

X_model = df[["trip_distance", "passenger_count", "hour"]]
y_model = df["total_amount"]

y_pred = model.predict(X_model)

r2 = r2_score(y_model, y_pred)
mae = mean_absolute_error(y_model, y_pred)

col1, col2 = st.columns(2)
col1.metric("R² Score", f"{r2:.3f}")
col2.metric("Mean Absolute Error", f"${mae:.2f}")

st.markdown("""
**What these metrics mean:**  
- R² Score measures how well the model explains revenue variation.  
- Mean Absolute Error shows the average difference between predicted and actual revenue.  

These metrics help evaluate the reliability of the prediction model.
""")

st.markdown("---")
st.markdown("Developed for Academic Mini Project | Data Science & Machine Learning")