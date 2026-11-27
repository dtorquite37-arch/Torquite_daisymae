# Agricultural Commodity Price Trend Classification and Forecasting Dashboard
San Francisco Public Market, Agusan del Sur (Capstone 1 prototype)

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Data
- `data/actual_sample_2026-06-18.csv`: REAL Bantay Presyo record (one week) transcribed from the market form.
- `data/demo_weekly_prices_SYNTHETIC.csv`: SYNTHETIC 104-week history made by `make_demo_data.py` for demonstration only. Not an actual finding.
- Replace with real weekly records (upload in the sidebar) once the market office releases them.

## Modules (per guidelines)
Data exploration, data mining analysis (Random Forest trend classification; ARIMA vs naive forecasting), interactive visualization, interpretation, decision support, reporting.

## Deploy
Push to GitHub, then deploy `app.py` on Streamlit Community Cloud (verify current steps in docs.streamlit.io).
