# Wellness Tourism Package Prediction
This project estimates propensity to purchase before outreach using a leakage-aware classification pipeline.

## Run the stages
From the repository root, use the declared Python dependencies:

```sh
pip install -r requirements.txt
python -m model_building.check_data
python -m model_building.partition
ENABLE_MLFLOW=1 python -m model_building.fit_booster
python -m model_building.smoke_test
streamlit run deployment/app.py
```

The Actions workflow registers data, publishes train/test splits as an artifact, downloads them for tuning, records all candidates and commits a tested model to main. The Streamlit application entry point is `deployment/app.py`. Select Python 3.12 for compatibility. The historical purchase outcome is a proxy, not a confirmed Wellness-specific response.
