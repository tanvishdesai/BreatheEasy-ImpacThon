# Implementation Guide: BreatheEasy

## Project Title
**BreatheEasy - Hyperlocal Air Quality Forecaster with Community Alert System**

## Problem & Solution
*   **Problem:** Air pollution in Indian cities is a major health crisis, but existing forecasts are often too general (city-wide) and lack actionable alerts for vulnerable groups.
*   **Solution:** A hyperlocal prediction model that uses satellite and weather data to forecast PM2.5 levels 24-48 hours in advance and sends personalized alerts (SMS/Email) to users.

## Architecture
```mermaid
graph TD
    A[Data Sources (NASA/OpenWeather)] -->|Fetch API| B[Data Ingestion Pipeline]
    B -->|Preprocess (Clean/Normalize)| C[Time Series Dataset]
    C -->|Train/Inference| D[LSTM Model]
    D -->|Forecast (Next 24h)| E[Prediction Database]
    F[User/Web App] -->|Subscribe (Location/Health)| G[User Database]
    E & G -->|Match Conditions| H[Alert Engine]
    H -->|Send Notification| I[Twilio (SMS) / SendGrid (Email)]
    E -->|Visualize| J[Dashboard (Streamlit/Folium)]
```

## Tech Stack
*   **Frontend:** Streamlit (for the dashboard).
*   **Backend:** Python.
*   **ML/AI:** TensorFlow/Keras (LSTM), Scikit-learn.
*   **Data Sources:**
    *   **OpenWeatherMap API** (Current weather).
    *   **NASA POWER** or **AQICN API** (Historical Air Quality).
*   **Notifications:** Twilio (SMS) or simple SMTP (Email).

## Modules
1.  **Data Fetcher Module:** Scripts to pull historical AQI, Temperature, Humidity, and Wind Speed data.
2.  **Preprocessing Module:** Handles missing values, normalizes data (0-1 scale), and creates sliding windows for time-series training (e.g., use past 7 days to predict next 1 day).
3.  **Prediction Engine:** The trained LSTM model.
4.  **Alert System:** Checks if predicted PM2.5 > Threshold (e.g., 100) and triggers alerts.
5.  **Visualization:** Interactive map showing color-coded AQI markers.

## ML Model & Training
*   **Model Architecture:** **LSTM (Long Short-Term Memory)** networks. They are perfect for time-series forecasting because they remember long-term dependencies.
*   **Input Features:** `[PM2.5(t-1), Temp(t-1), Humidity(t-1), Wind(t-1), ...]`
*   **Output:** `PM2.5(t+1)`
*   **Dataset:**
    *   **CPCB (Central Pollution Control Board)** historical data for Ahmedabad/Delhi.
    *   **Kaggle:** "Air Quality Data in India (2015-2020)".
    *   *Note:* For the hackathon, you can train on a static CSV download to ensure stability.

## Implementation Steps
1.  **Data Collection:** Download a CSV of daily AQI data for a specific city (e.g., Ahmedabad) for the last 5 years.
2.  **Model Training:**
    *   Split data into Train (80%) and Test (20%).
    *   Build a simple LSTM model: `Input -> LSTM(50 units) -> Dense(1)`.
    *   Train for 50 epochs.
3.  **Backend Logic:**
    *   Create a function `predict_tomorrow(current_data)` that loads the saved model and outputs a value.
4.  **Alert Simulation:**
    *   Write a script: `if prediction > 150: send_sms("High Pollution Alert!")`.
5.  **Dashboard:**
    *   Use Streamlit to plot a line chart: "Actual vs Predicted".
    *   Show a gauge chart for "Tomorrow's Forecast".
