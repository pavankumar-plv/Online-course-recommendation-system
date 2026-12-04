# Online Course Recommendation System

An interactive Streamlit application for exploring online courses using a hybrid recommendation model.

## Live application

[Open the Streamlit app](https://online-course-recommendation-system-smguemntyycew4n2b9nays.streamlit.app/)

## Features

- Hybrid recommendations for existing learners: collaborative filtering (50%), content-based filtering (35%) and popularity fallback (15%).
- New-learner experience using the catalogue fallback ranking.
- Filters for course title, difficulty, certification and maximum price.
- Searchable course catalogue with CSV download.
- Evaluation dashboard for precomputed Precision@K, Recall@K, NDCG@K and HitRate@K metrics.
- Clear diagnostics if the saved model artifact is missing or incompatible.

## Repository structure

- app.py — Streamlit application
- recommender_bundle.joblib — fitted recommendation model and supporting matrices
- course_catalogue.csv — course catalogue
- evaluation_metrics.csv — offline evaluation metrics
- requirements.txt — pinned Python dependencies
- Online_Course_Recommendation_System_Improved (1).ipynb — project notebook

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/.
2. Select the existing app or create a new app.
3. Repository: pavankumar-plv/Online-course-recommendation-system
4. Branch: main
5. Main file path: app.py
6. Open **Advanced settings** and select **Python 3.12**.
7. Save and deploy.

**Important:** Community Cloud's Python version is selected in the app's Advanced settings. A runtime.txt file does not change the Python version. If the current app was created using Python 3.14, delete and redeploy it with Python 3.12; Community Cloud does not support changing the Python version in place.

## Run locally

Use Python 3.12 to match the deployment environment.

~~~bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
~~~

## Model compatibility

The saved recommender_bundle.joblib contains fitted scikit-learn objects. This repository pins scikit-learn 1.6.1. Keep the runtime and package versions aligned with the environment that created the artifact. If the bundle was serialized with another scikit-learn version, regenerate it in the pinned environment rather than assuming cross-version pickle compatibility.

## Evaluation note

The values in evaluation_metrics.csv are precomputed offline results. Interpret them in the context of the notebook's train/test split and evaluation method. They are not live recommendation probabilities.

## Technology

Python · Streamlit · Pandas · NumPy · SciPy · Scikit-learn · Joblib
