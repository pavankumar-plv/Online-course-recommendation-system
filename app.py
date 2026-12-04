
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import csr_matrix

st.set_page_config(page_title="Course Recommendation System", page_icon="🎓", layout="wide")
st.title("🎓 Online Course Recommendation System")
st.caption("Personalized course discovery using content-based and collaborative filtering.")

@st.cache_resource
def load_bundle():
    return joblib.load("recommender_bundle.joblib")

B = load_bundle()
catalogue = B["catalogue"]
interactions = B["interactions"]
X_content = B["X_content"]
X_ui = B["X_ui"]
course_ids = B["course_ids"]
course_to_idx = B["course_to_idx"]
user_to_idx = B["user_to_idx"]
item_to_idx = B["item_to_idx"]
cf_nn = B["cf_nn"]

def collaborative(user_id, top_n=40):
    if user_id not in user_to_idx:
        return pd.DataFrame()
    profile = X_ui.getrow(user_to_idx[user_id])
    if profile.nnz == 0:
        return pd.DataFrame()
    scores = np.zeros(X_ui.shape[1])
    for item_idx, strength in zip(profile.indices, profile.data):
        dist, neigh = cf_nn.kneighbors(X_ui.T.getrow(item_idx),
                                       n_neighbors=min(31, X_ui.shape[1]))
        for d, j in zip(dist.ravel(), neigh.ravel()):
            if j != item_idx:
                scores[j] += float(strength) * max(0.0, 1-float(d))
    scores[profile.indices] = -1
    order = np.argsort(scores)[::-1]
    ids = [int(B["item_ids"][i]) for i in order if scores[i] > 0][:top_n]
    return pd.DataFrame({"course_id":ids, "cf_score":[scores[item_to_idx[x]] for x in ids]})

def content_for_user(user_id, top_n=40):
    hist = interactions[interactions.user_id == user_id]
    if hist.empty:
        return pd.DataFrame()
    profile = np.zeros(X_content.shape[1])
    total = 0.0
    for r in hist.itertuples():
        idx = course_to_idx.get(int(r.course_id))
        if idx is not None:
            w = float(r.preference_strength)
            profile += X_content.getrow(idx).toarray().ravel() * w
            total += w
    if total == 0:
        return pd.DataFrame()
    scores = np.asarray(X_content @ (profile/total)).ravel()
    seen = set(hist.course_id.astype(int))
    order = np.argsort(scores)[::-1]
    ids = [int(course_ids[i]) for i in order if int(course_ids[i]) not in seen][:top_n]
    return pd.DataFrame({"course_id":ids, "content_score":[scores[course_to_idx[x]] for x in ids]})

def recommend(user_id=None, interest="All", difficulty="All", top_n=10):
    if user_id is not None and user_id in user_to_idx:
        cf = collaborative(user_id)
        cb = content_for_user(user_id)
        scores = catalogue[["course_id"]].copy()
        if not cf.empty:
            cf["cf_score"] = cf.cf_score/(cf.cf_score.max() or 1)
            scores = scores.merge(cf[["course_id","cf_score"]], on="course_id", how="left")
        else:
            scores["cf_score"] = 0.0
        if not cb.empty:
            cb["content_score"] = cb.content_score/(cb.content_score.max() or 1)
            scores = scores.merge(cb[["course_id","content_score"]], on="course_id", how="left")
        else:
            scores["content_score"] = 0.0
        pop = catalogue[["course_id", "fallback_score"]].rename(columns={"fallback_score":"pop_score"})
        pop["pop_score"] = pop["pop_score"]/(pop["pop_score"].max() or 1)
        scores = scores.merge(pop, on="course_id", how="left")
        scores[["cf_score","content_score","pop_score"]] = scores[["cf_score","content_score","pop_score"]].fillna(0)
        scores["score"] = .50*scores.cf_score + .35*scores.content_score + .15*scores.get("pop_score", 0)
        seen = set(interactions.loc[interactions.user_id == user_id,"course_id"].astype(int))
        scores = scores[~scores.course_id.isin(seen)]
        result = scores.merge(catalogue, on="course_id", how="left")
    else:
        result = catalogue.copy()
        result["score"] = result["fallback_score"]
    if interest != "All":
        result = result[result.course_name == interest]
    if difficulty != "All":
        result = result[result.difficulty_level == difficulty]
    return result.sort_values(["score","rating"], ascending=False).head(top_n)

with st.sidebar:
    st.header("Your preferences")
    mode = st.radio("Recommendation mode", ["Existing learner", "New learner"])
    user_id = None
    if mode == "Existing learner":
        user_text = st.text_input("Enter learner ID", placeholder="e.g. 15796")
        if user_text.strip():
            try:
                user_id = int(user_text)
            except ValueError:
                st.error("Learner ID must be an integer.")
    course_options = ["All"] + sorted(catalogue.course_name.dropna().unique().tolist())
    interest = st.selectbox("Course interest", course_options)
    difficulties = ["All"] + sorted(catalogue.difficulty_level.dropna().unique().tolist())
    difficulty = st.selectbox("Preferred difficulty", difficulties)
    top_n = st.slider("Number of recommendations", 3, 20, 10)

if mode == "Existing learner" and user_id is not None and user_id not in user_to_idx:
    st.warning("Learner ID not found. Showing new-learner recommendations.")
    user_id = None

results = recommend(user_id, interest, difficulty, top_n)
c1,c2,c3 = st.columns(3)
c1.metric("Courses in catalogue", f"{catalogue.course_id.nunique():,}")
c2.metric("Learners in dataset", f"{interactions.user_id.nunique():,}")
c3.metric("Recommendations shown", len(results))
st.subheader("Recommended courses")
if results.empty:
    st.info("No courses match those filters. Try selecting All for interest or difficulty.")
else:
    for _, row in results.iterrows():
        with st.container(border=True):
            left, right = st.columns([4,1])
            left.markdown(f"**{row.course_name}**")
            left.write(f"Course ID: {int(row.course_id)} · Instructor: {row.instructor}")
            left.write(f"Difficulty: {row.difficulty_level} · Duration: {row.course_duration_hours:.1f} hours")
            left.write(f"Certification: {row.certification_offered} · Study materials: {row.study_material_available}")
            left.write(f"Price: {row.course_price:.2f} · Average rating: {row.rating:.2f}/5")
            right.metric("Popularity", int(row.popularity))
st.caption("Recommendations are generated from the supplied interaction dataset. Scores are ranking signals, not probabilities.")
