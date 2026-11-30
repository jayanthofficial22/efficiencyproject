# Run
pip install -r requirements.txt
python pipeline.py   # trains models, writes scored.csv, model.joblib, metrics.json, shap_importance.csv
streamlit run app.py
