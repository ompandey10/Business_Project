# 🚖 Taxi Demand & Revenue Dashboard

An interactive Streamlit dashboard that analyzes taxi trip data to understand demand patterns, revenue trends, and trip segmentation using Machine Learning.

## 📌 Project Overview

This project connects data analysis with economic concepts such as demand behavior and revenue optimization. It uses:
- **Linear Regression** for revenue prediction
- **K-Means Clustering** for trip segmentation
- **Interactive visualizations** for demand and revenue analysis

## 🎯 Features

### 📈 Key Performance Indicators
- Total trips analyzed
- Average revenue per trip
- Average trip distance

### 📊 Demand & Revenue Analysis
- Hourly taxi demand patterns
- Revenue distribution throughout the day
- Insights for pricing and fleet optimization

### 📍 Trip Segmentation (K-Means Clustering)
- Groups trips based on distance and fare
- Identifies short, medium, and long-distance trip segments
- Helps focus on high-revenue segments

### 💰 Revenue Prediction
- Predicts total fare based on:
  - Trip Distance
  - Passenger Count
  - Hour of Day
- Real-time predictions via sidebar inputs

### 📉 Model Performance
- R² Score evaluation
- Mean Absolute Error metrics

## 🛠️ Tech Stack

- **Python** - Core programming language
- **Streamlit** - Web dashboard framework
- **Pandas & NumPy** - Data manipulation
- **Plotly** - Interactive visualizations
- **Scikit-learn** - Machine Learning (Linear Regression, K-Means)

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/Swaraj2259/Taxi-Demand-Revenue-Dashboard.git
cd Taxi-Demand-Revenue-Dashboard
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## 📁 Project Structure

```
├── app.py                  # Main Streamlit application
├── cleaned_taxi_data.csv   # Preprocessed taxi trip dataset
├── model.pkl               # Trained Linear Regression model
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 📊 Dataset

The dataset contains cleaned taxi trip records with features including:
- Trip distance
- Fare amount
- Passenger count
- Hour of day
- Total amount

## 🎓 Academic Project

Developed for Academic Mini Project | Data Science & Machine Learning

## 📝 License

This project is open source and available for educational purposes.
