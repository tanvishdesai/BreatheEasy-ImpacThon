# BreatheEasy — Hyperlocal Air Quality Forecaster (Physics-first baseline + Lightweight Local Corrector) + Community Alert System

---

## Problem & Solution (revised)

**Problem:** Air pollution in Indian cities is a major health crisis. Many forecasts are too coarse (region/city-level) or fail to capture short-term spikes (stubble burning, inversion nights), and they rarely deliver personalized, actionable alerts for vulnerable people.

**Solution:** Use a **physics-first baseline** — Copernicus CAMS PM2.5 forecasts + ERA5 meteorology — augmented with **fire detections (NASA FIRMS)** and **ground truth sensors (OpenAQ / CPCB)**. Train a **small, fast ML corrector** that learns local biases and micro-scale corrections (traffic, local sources, sensor quirks). Deliver 24–48 hour hyperlocal forecasts and personalized SMS/Email alerts via a Streamlit dashboard and alerts engine.

---

## Architecture (high-level)

```mermaid
graph TD
  A[Data Sources]
  A --> A1[ERA5 (winds, BLH, temp, humidity, rain)]
  A --> A2[CAMS -> PM2.5 forecast, AOD, emissions]
  A --> A3[NASA FIRMS -> fire counts & FRP]
  A --> A4[OpenAQ / CPCB -> ground-truth station observations]
  A --> A5[User Subscriptions (location, health profile)]

  A1 & A2 & A3 & A4 --> B[Data Ingestion Pipeline]
  B --> C[Preprocessing & Feature Store]
  C --> D[Baseline Builder (CAMS + ERA5 fusion)]
  D --> E[Lightweight Corrector (LightGBM / XGBoost / Tiny GRU)]
  E --> F[Prediction DB (24–48h forecasts)]
  F & A5 --> G[Alert Engine (rules + personalization)]
  F --> H[Streamlit Dashboard + Folium map]
  G --> I[Notifications (Twilio / SendGrid / SMTP)]
```

---

## Tech Stack (final)

* **Data & Baselines:**

  * *CAMS* — atmospheric composition and PM2.5 forecasts (baseline).
  * *ERA5* — meteorology (winds, boundary-layer proxies, temp, humidity, precipitation).
  * *NASA FIRMS* (VIIRS) — active fire detections & fire radiative power (FRP).
  * *OpenAQ / CPCB* — ground-truth sensor data for training/validation.
* **Backend / Orchestration:** Python, Prefect or Airflow (recommended for scheduled ingestion & jobs).
* **Storage / Feature Store:** S3 + Parquet for raw/processed; PostgreSQL/TimescaleDB for user/forecast DB.
* **Modeling:** LightGBM / XGBoost (primary); optional tiny GRU for sequence-aware corrections.
* **Serving & UI:** FastAPI for endpoints; Streamlit for dashboard; Folium/Leaflet for maps.
* **Notifications:** Twilio (SMS), SendGrid/SMTP (email).
* **Monitoring:** Basic logging + Prometheus/Grafana (optional); daily model-performance dashboard.

---

## Modules (revised and concrete)

1. **Data Fetcher Module**

   * CAMS: fetch PM2.5 forecasts (0–72h), AOD, emissions (via Copernicus CDS).
   * ERA5: fetch 10m_u, 10m_v, 2m_temperature, total_precipitation, boundary layer height, etc. (Copernicus CDS).
   * NASA FIRMS: fetch VIIRS active-fire CSV/GeoJSON for region/time.
   * OpenAQ / CPCB: ingest station observations (OpenAQ API = immediate; CPCB data mirrored or via WAQI if needed).
   * Schedule: run every 6–12 hours to pick up new CAMS/ERA5 forecasts.

2. **Preprocessing & Baseline Builder**

   * Reproject gridded data and extract or bilinear-interpolate to each station lat/lon or fine grid tile.
   * Build CAMS baseline at each station/time (CAMS_PM25_for_T).
   * Add ERA5 meteorological features per station/time.
   * Aggregate FIRMS into features (fire_count_Xkm, frp_sum_Xkm).
   * Save raw + processed features in Parquet; register feature schema/version.

3. **Feature Engineering**

   * Target: `delta = observed_PM25 − CAMS_PM25`.
   * Derived features: wind_speed, wind_dir, stagnation_index (low wind & low BLH), rolling means/std, lag features (1h, 24h), day/hour cyclical encodings, holiday flags, station metadata (type/elevation).
   * Categorical handling: station IDs (small embedding or one-hot clusters).
   * Persist scalers & encoders for deployment.

4. **Lightweight Prediction Engine (corrector)**

   * **Goal:** predict `delta` (a small correction) for each station and forecast lead.
   * **Recommended models (order):** LightGBM → XGBoost → Tiny GRU (if sequence matters).
   * Train on multiple stations (transfer learning), validate on held-out station/time. Use time-series cross-validation (walk-forward).
   * Save model artifacts (model binary, feature list, scaler, training metadata).

5. **Batch Inference & Prediction DB**

   * After each CAMS/ERA5 ingest, run batch inference for all stations / grid points and leads (0–72h).
   * Compute `corrected_pm25 = cams_pm25 + delta_hat`.
   * Store predictions per lead in Prediction DB (Postgres/TimescaleDB) or S3 (Parquet) for high-throughput serving.

6. **Alert Engine**

   * Rules: per-user or per-profile thresholds (e.g., >100, >150, >250 μg/m³).
   * Personalization: increase sensitivity for asthma/children/elderly; multiple threshold tiers with tailored advice.
   * Suppression: avoid duplicate alerts; implement all-clear notifications when conditions fall below thresholds.
   * Confidence gating: only send alerts if model confidence > threshold (e.g., ensemble variance, LightGBM predictive interval).

7. **Visualization & UX**

   * Streamlit dashboard:

     * Map view: color-coded corrected PM2.5 (tomorrow / 24–48h) with station overlays.
     * Station view: time-series CAMS vs corrected vs observed.
     * Subscribe UI: register phone/email + health profile + location.
     * Explainability: SHAP summary / per-prediction explanation (what drove the correction).
   * API (FastAPI): endpoints for station forecasts, point predictions (on-demand), user subscription management.

---

## ML Model & Training (concrete)

* **Objective:** minimize MAE on `delta` (µg/m³). Monitor RMSE & event detection metrics.
* **Target:** `delta = Observed_PM25(t) − CAMS_PM25_forecast(t)`
* **Key features:**
  `CAMS_PM25`, `ERA5_u`, `ERA5_v`, `wind_speed`, `BLH`, `2m_temp`, `humidity`, `precip_prob`, `fire_count_nearby`, `frp_sum_nearby`, `lag_obs_24h`, `rolling_mean_3`, `day_of_year_sin/cos`, `hour_of_day_sin/cos`, `station_type`.
* **Modeling flow:**

  1. Baseline: LightGBM regressor predicting `delta`. Hyperparams: `num_leaves=31`, `learning_rate=0.05`, `n_estimators=500`, `early_stopping_rounds=50`.
  2. Evaluate on hold-out time-window; compute MAE, RMSE, R², event recall/precision for >150 µg/m³.
  3. Optional: small GRU for sequences if large station-level data exists, or ensemble LightGBM + GRU blender.
* **Validation:** walk-forward (time-series) splits; final 20% of target city as holdout.
* **Explainability:** SHAP per prediction and global feature importance for judge slides.

---

## Implementation Steps (actionable)

1. **Data collection (Day 0)**

   * CAMS: download PM2.5 forecasts for your region (0–72h leads) via Copernicus CDS.
   * ERA5: download required meteorology variables for the same timestamps and bounding box.
   * FIRMS: download VIIRS/GLM active-fire data for the period of interest.
   * OpenAQ / CPCB: pull station observations (OpenAQ API is immediate; use CPCB mirrors or WAQI token if necessary).

2. **Baseline building**

   * For each station and lead, extract CAMS PM2.5 forecast and ERA5 weather features.
   * Align with observed PM2.5 timestamps to compute `delta`.

3. **Feature engineering**

   * Build derived features and lag windows; save feature dataset (Parquet). Persist scalers/encoders.

4. **Train corrector**

   * Train LightGBM on `delta`. Use early stopping and walk-forward CV. Save model artifact + metadata.

5. **Evaluate**

   * Produce plots: Baseline vs Corrected vs Observed; event detection confusion matrix; table with MAE/RMSE/R² improvements.

6. **Deploy**

   * Batch inference job after each ingest to precompute corrected forecasts. Save to DB.
   * FastAPI to serve predictions and on-demand corrections for arbitrary lat/lon.
   * Streamlit dashboard to visualize forecasts and subscribe to alerts.

7. **Alerts**

   * Hourly alert worker reads Prediction DB, applies user thresholds, sends SMS/email (Twilio/SendGrid), logs notifications.

8. **Monitoring & retrain**

   * Retrain weekly (or daily during active fire season). Monitor daily MAE per station and set drift alerts.

---

## Alerting & UX (hackathon-focused)

* Provide personalized thresholds and health-advice text templates.
* Example alert:
  *High Pollution Alert — Ahmedabad — Tomorrow (24h): PM2.5 predicted 172 µg/m³. Advice: reduce outdoor activity; wearing N95 advised for children & elderly.*
* Reduce noise: combine threshold + confidence filter + suppression window.
* Include a one-tap “I got this” or “remind me later” flow on alerts for user control.

---

## Minimal Hackathon MVP (48-hour)

1. Ingest: CAMS baseline for last 6 months + latest tiles.
2. Ingest: ERA5 weather for same period.
3. Ingest: VIIRS fire counts (FIRMS) for same period.
4. Ingest: OpenAQ station observations (6 months).
5. Build training CSV: features + `delta`.
6. Train LightGBM corrector and save model.
7. Batch inference that computes corrected tomorrow PM2.5 for key stations.
8. Streamlit dashboard:

   * Map with corrected tomorrow PM2.5.
   * Station time-series (observed / CAMS / corrected).
   * Simulated SMS (console log) or Twilio sandbox.

---

## Quick Implementation Checklist (copy/paste)

* [ ] CAMS API access + region tiles (done).
* [ ] ERA5 downloads for your bounding box (via Copernicus CDS).
* [ ] FIRMS (VIIRS) fire data + filtering for region.
* [ ] OpenAQ pulls for station observations (no auth).
* [ ] Feature engineering script (alignment, lags, derived features).
* [ ] Train LightGBM corrector (persist model & scalers).
* [ ] Batch inference & predictions DB (Parquet/Postgres).
* [ ] FastAPI endpoints for forecasts & on-demand prediction.
* [ ] Streamlit dashboard + map (Folium).


---

## Why this will win the hackathon

* Combines **physics-grade baselines** (CAMS + ERA5) with a **practical, explainable ML correction** — judges see scientific rigor + product usability.
* System is **fast to prototype** and **deployable** within the hackathon constraints.
* Emphasize **hyperlocal impact** (station-level corrections + personalized alerts) and **responsible UX** (suppression, confidence).

---

## Next immediate actions (what I can do for you right now)

Tell me which of these you want me to generate next and I’ll produce runnable code/templates immediately (ready to paste into your repo):

* `fetch_era5.py` (CDS download script + xarray extraction to station-level CSV)
* `make_features.py` (align CAMS, ERA5, FIRMS, OpenAQ; build training Parquet)
* `train_corrector.py` (LightGBM training script with walk-forward split and artifact save)
* `predict_batch.py` (batch inference job that writes `predictions_latest.parquet`)
* Streamlit skeleton (`streamlit_app.py`) + FastAPI skeleton (`app.py`)
* Alert worker script (`alert_worker.py`) using Twilio/SendGrid

Which script should I generate first?
