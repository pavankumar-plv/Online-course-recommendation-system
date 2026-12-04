# Online Course Recommendation System

Streamlit course recommender using content-based filtering, item-item collaborative filtering, and a popularity/quality fallback.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- app.py: Streamlit interface
- recommender_bundle.joblib: trained models and data
- course_catalogue.csv: course catalogue export
- evaluation_metrics.csv: offline ranking evaluation
- requirements.txt: Python dependencies

The preference strength is an engineered proxy, not a ground-truth satisfaction label. Offline ranking metrics measure recovery of held-out historical interactions, not real-world learner satisfaction.
