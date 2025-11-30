# BreatheEasy — Revised (Physics-first) Project Description

Below is your original project description **rewritten** to use a physics-first pipeline: **GraphCast (or another high-res weather foundation model) + CAMS PM2.5 + fire emissions** as the baseline, with a **lightweight ML corrector** on top. This keeps everything hackathon-friendly (fast to prototype), maximizes forecast skill, and keeps your alert / dashboard UX exactly as you wanted.

---

# Project Title

**BreatheEasy — Hyperlocal Air Quality Forecaster (Physics-driven baseline + lightweight local corrector) + Community Alert System**

---

# Problem & Solution

**Problem:** Air pollution in Indian cities is a major health crisis; many existing forecasts are too coarse (city/region-level) or miss short-term spikes (stubble burning, inversion nights), and they rarely provide personalized, actionable alerts for vulnerable people.

**Solution:** Use state-of-the-art weather & atmospheric composition forecasts (GraphCast / similar for meteorology + CAMS for chemistry & PM2.5 + fire emissions) as a **physics-informed baseline**, then train a **small, fast ML corrector** that learns local biases and micro-scale corrections (traffic, local sources, sensor quirks). Deliver 24–48 hour hyperlocal forecasts and personalized alerts (SMS/Email) through a Streamlit dashboard and an alerts engine.

---

# Architecture (high-level)

```mermaid
graph TD
  A[Data Sources]
  A --> A1[GraphCast / Weather model -> wind, BLH, temp, humidity]
  A --> A2[CAMS -> PM2.5 forecast, AOD, emissions]
  A --> A3[Fire emissions (VIIRS/GLM) & OpenAQ / CPCB sensors]
  A --> A4[User Subscriptions (location, health profile)]

  A1 & A2 & A3 --> B[Data Ingestion Pipeline]
  B --> C[Preprocessing & Feature Store]
  C --> D[Baseline Builder (CAMS + GraphCast fusion)]
  D --> E[Lightweight Corrector (XGBoost / LightGBM / Tiny GRU)]
  E --> F[Prediction DB (24–48h forecasts)]
  F & A4 --> G[Alert Engine (rules + personalization)]
  F --> H[Streamlit Dashboard + Folium map]
  G --> I[Notifications (Twilio, SMTP)]
```

---

# Tech Stack

* **Data & Baselines:** GraphCast / other high-res meteorology model (winds, BLH, humidity), Copernicus CAMS (PM2.5, AOD, emissions), VIIRS/INTEGRATED fire products for active fire counts/emissions, CPCB/OpenAQ sensor networks for ground truth.
* **Backend / Orchestration:** Python, Airflow or Prefect (for scheduled fetch + pipeline).
* **Feature Store / DB:** PostgreSQL / TimescaleDB / S3 + parquet for offline.
* **Modeling:** LightGBM / XGBoost as the primary corrector. (Optionally a tiny GRU for sequence-aware corrections.)
* **Serving & UI:** FastAPI for model endpoints, Streamlit for demo dashboard, Folium/Leaflet for map.
* **Notifications:** Twilio for SMS, SendGrid/SMTP for email.
* **Monitoring:** Prometheus + Grafana or a simple logging + error-rate dashboard.

---

# Modules (revised)

1. **Data Fetcher Module**

   * Fetch CAMS PM2.5 forecasts (hourly/daily fields) and CAMS emissions/AOD.
   * Fetch GraphCast/other weather fields (wind_u, wind_v, boundary layer height, 2m temperature, humidity, precipitation probability).
   * Fetch VIIRS/GLM fire counts and active-fire radiative power.
   * Ingest ground truth sensor data (CPCB / OpenAQ) and static station metadata (lat/lon, station type).
   * Schedule: run every 6–12 hours for 0–72h forecasts.

2. **Preprocessing & Baseline Builder**

   * Reproject gridded data to your city bounding box, extract the nearest grid cell or bilinear interpolate to user lat/lon.
   * Build a **CAMS baseline**: the raw CAMS PM2.5 forecast for each grid cell/time.
   * Add meteorological features from GraphCast: wind magnitude/direction, BLH, humidity, rainfall, temperature.
   * Add local features: station type, elevation, day-of-week, holiday flag, recent sensor residuals.
   * Normalize/scalers saved for deployment.

3. **Feature Engineering**

   * Residual features: `residual = observed_PM25 - CAMS_PM25` (for training).
   * Meteorological interaction features: stagnation index = low wind & low BLH, wind convergence flags.
   * Fire impact features: fire_count_nearby, fire_radiative_power_sum.
   * Lag features: past 24h/48h observed PM2.5, rolling means/std.
   * Categorical: station_id embedding or station cluster id (small one-hot or embedding).

4. **Lightweight Prediction Engine (corrector)**

   * **Goal:** predict `delta = observed_PM25 - CAMS_PM25` (or directly predict a small correction factor).
   * Best model choices for hackathon:

     * **XGBoost/LightGBM** (tabular, fast, robust) — recommended baseline.
     * **Tiny GRU** (if sequence dynamics matter), but only if you have many datapoints per station.
   * Train on multiple stations (transfer learning) but validate on held-out station/time.

5. **Alert Engine**

   * Rule: if `predicted_PM25 > threshold_per_user` then alert. Allow multi-level thresholds (100, 150, 250).
   * Personalization: user health profile (asthma, children, elderly) raises sensitivity.
   * Rate-limit & suppression: avoid duplicate alerts; include "all-clear" notifications.

6. **Visualization**

   * Streamlit dashboard with:

     * Map: color-coded hyperlocal predicted PM2.5 (tomorrow, 24–48h).
     * Time-series: CAMS baseline vs corrected forecast vs sensors.
     * Gauge card for "Tomorrow's Forecast" with health advisory language.
     * Subscribe UI for SMS/Email alerts.

---

# ML Model & Training (concrete)

* **Objective:** minimize MAE on `delta` (or on forecasted PM2.5 if you prefer).
* **Target variable:** `delta = Observed_PM25(t) - CAMS_PM25_forecast(t)`
* **Features:** `[CAMS_PM25, GraphCast_wind_u, wind_v, BLH, temp, humidity, rain_prob, fire_count, fire_radiative_power, lag_obs_24h, rolling_mean_3, day_of_year_sin/cos, station_type]`
* **Models to try (order):**

  1. **LightGBM regressor** (fast training, handles missing, good SHAP explainability)

     * Hyperparams: `num_leaves=31, learning_rate=0.05, n_estimators=500, early_stopping_rounds=50`
  2. **XGBoost** (similar)
  3. **Small GRU** (1-2 layers, 64 units) if you want sequence memory
  4. **Ensemble**: LightGBM + small GRU blender (only if time permits)
* **Validation:** time-series split (walk-forward). Keep final 20% of target city as holdout.
* **Metrics to report:** MAE (µg/m³), RMSE, R², and *binary* hit-rate for >150 µg/m³ events (recall, precision).
* **Explainability:** SHAP values per prediction to show judges why the model corrected (wind change, fire spike).

---

# Implementation Steps (practical, step-by-step)

1. **Data Collection (Day 0)**

   * Download CAMS PM2.5 forecast tiles for your region (0–72h). (CAMS APIs / Copernicus).
   * Download GraphCast or a high-res weather forecast dataset for wind/BLH/etc. (or use ERA5 if needed).
   * Pull VIIRS fire detections for the same time window.
   * Pull CPCB/OpenAQ station observations for training period (past 2–5 years).

2. **Build Baseline**

   * For each station location and forecast lead time, extract CAMS forecast → `CAMS_PM25(t+lead)`.
   * Align station observations with forecast lead times to compute residuals.

3. **Feature Engineering**

   * Create meteorological features at the station lat/lon from GraphCast data for each lead time.
   * Create binary flags for holidays/Diwali-like events (optional).
   * Normalize features; save scaler objects.

4. **Train Corrector**

   * Train LightGBM to predict `delta`.
   * Use time-series cross validation (preserve temporal order).
   * Monitor MAE on holdout and "peak event" F1.

5. **Evaluation**

   * Compare three curves on test set: Observed, CAMS baseline, Corrected forecast.
   * Compute metrics and create judges' plots (actual vs baseline vs corrected, plus event confusion matrix).

6. **Deploy**

   * Export LightGBM model as a binary.
   * Create a FastAPI endpoint: feed CAMS + GraphCast + station_id → returns corrected PM2.5 for 24/48h leads.
   * Streamlit pulls predictions and displays map/time-series.
   * Alert engine runs hourly and sends SMS/email via Twilio/SMTP.

7. **Monitoring & Retro-fit**

   * Log performance per station. If errors drift, retrain weekly.
   * Add a confidence measure (e.g., predicted_std from small ensemble) and suppress alerts when confidence is low.

---

# Alerting & UX (hackathon focus)

* **Personalized thresholds**: allow users to set thresholds or choose a health profile.
* **Message example:**

  * *High Pollution Alert — Ahmedabad — Tomorrow (24h): PM2.5 predicted 172 µg/m³. Advice: reduce outdoor activity; mask recommended for children & elderly.*
* **Reduce noise:** only alert if predicted PM2.5 > threshold and prediction confidence > 0.6.

---

# Why this will win the hackathon

* **Judges look for impact & novelty.** You’ll show:

  1. You used **state-of-the-art weather & atmospheric models** (GraphCast + CAMS) — shows technical maturity.
  2. You applied a **practical ML correction layer** — efficient, explainable, and deployable within hackathon time.
  3. You **address hyperlocal needs** (station-level corrections + personalized alerts).
  4. You have **clear evaluation** and a guardrail (confidence, suppression) — real product thinking.

**Talking points for the pitch:**

* “We combine global physics-grade forecasts (CAMS/GraphCast) with a lightweight local corrector to produce hyperlocal, actionable PM2.5 alerts.”
* “Our system corrects coarse model biases from transport and emissions using local sensor feedback and fire detections.”
* “Fast to deploy — LightGBM corrector + FastAPI + Streamlit — results in 24–48h forecasts with substantially improved event recall.”

---

# Minimal Hackathon MVP (what to build in 48 hours)

1. Data ingest: fetch CAMS PM2.5 for your city for the last 6 months + the latest map.
2. Fetch VIIRS fire counts for same period.
3. Pull last 6 months of station observations (CPCB/OpenAQ).
4. Build a LightGBM corrector to predict `delta`.
5. Make a Streamlit dashboard with:

   * Map visualization of corrected tomorrow PM2.5.
   * Single-station time-series comparison (observed, CAMS, corrected).
   * Subscribe button + simulated SMS trigger (Twilio sandbox or console log).
6. Prepare 2-minute demo script and 3 slides: Problem → Architecture → Results (include a clear metric improvement: baseline vs corrected).

---

# Quick Implementation Checklist (copy/paste)

* [ ] Get CAMS API access & download region tiles.
* [ ] Get GraphCast/ERA5 winds + BLH (or substitute ERA5 if GraphCast not accessible).
* [ ] Acquire VIIRS active fire data (APIs exist).
* [ ] Pull CPCB/OpenAQ station CSVs.
* [ ] Preprocess & align time series (forecast lead vs observation).
* [ ] Train LightGBM corrector (save model & scalers).
* [ ] Build FastAPI + Streamlit + Twilio integration.
* [ ] Create pitch slides & demo notebook.

---

