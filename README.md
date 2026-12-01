# AEP Critical Peak Day Predictor

**BDAA ML Track, Fall 2026 · Ameya Agarwala & Aaryan Gupta**

Forecasts AEP's peak electricity demand for tomorrow and flags likely *critical peak days* (above the 95th percentile of the past year's peaks), so a utility can call a critical peak pricing (CPP) event a day ahead.

| Model (tested on 2017–18) | Avg error | Critical days caught |
|---|---|---|
| Naive (tomorrow = today) | 1,022 MW (6.2%) | 16 of 29 |
| Linear regression | 655 MW (4.0%) | 23 of 29 |
| Random forest | 569 MW (3.5%) | 22 of 29 |
| **XGBoost** | **518 MW (3.1%)** | **23 of 29** (6 false alarms) |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data and trains the models (about 30 seconds).

## Data

- Load: Rob Mulla, *Hourly Energy Consumption* (PJM, AEP zone), Kaggle: https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption
- Weather: Open-Meteo Historical Weather API, Columbus, OH: https://open-meteo.com/en/docs/historical-weather-api

## Limitations

Tomorrow's actual temperature stands in for a weather forecast, so real-world error would be somewhat higher. One weather location covers a multi-state system. The test period has only 29 critical days.
