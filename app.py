from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "recommender_bundle.joblib"
METRICS = ROOT / "evaluation_metrics.csv"

st.set_page_config(page_title="Course Compass", page_icon="🎓", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.block-container{max-width:1220px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Manrope',sans-serif;letter-spacing:-.03em}
.hero{padding:1.7rem 1.9rem;border-radius:20px;background:linear-gradient(115deg,#102a43,#174c67 55%,#247a78);color:white;margin-bottom:1.2rem}
.hero h1{color:white;font-size:clamp(2rem,4vw,3rem);margin:0 0 .35rem}
.hero p{color:#d9edf2;margin:0}
.eyebrow{text-transform:uppercase;letter-spacing:.16em;font-size:.72rem;font-weight:700;color:#a9d9d5}
.meta{color:#637381;font-size:.88rem}
.reason{background:#eef6f5;color:#174c4a;border-radius:9px;padding:.55rem .75rem;font-size:.86rem}
div[data-testid="stMetric"]{background:#f5f8fa;border:1px solid #e6edf1;padding:.85rem 1rem;border-radius:14px}
[data-testid="stSidebar"]{border-right:1px solid #e8eef2}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<section class="hero"><div class="eyebrow">Learning, made personal</div>
<h1>Find your next course.</h1>
<p>Explore learning options with hybrid recommendations, course details and model evaluation.</p></section>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading recommendation model…")
def load_bundle(path, modified):
    obj = joblib.load(path)
    required = {"catalogue","interactions","X_content","X_ui","course_ids","course_to_idx","user_to_idx","item_to_idx","cf_nn","item_ids"}
    missing = required.difference(obj.keys())
    if missing:
        raise ValueError("Model bundle missing keys: " + ", ".join(sorted(missing)))
    return obj

@st.cache_data(show_spinner=False)
def load_metrics(path, modified):
    return pd.read_csv(path)

if not BUNDLE.exists():
    st.error("The model file recommender_bundle.joblib is missing from the repository root.")
    st.stop()
try:
    B = load_bundle(str(BUNDLE), BUNDLE.stat().st_mtime)
except Exception as exc:
    st.error("The saved recommendation model could not be loaded.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.info("This project pins scikit-learn 1.6.1. Select Python 3.12 in Streamlit Community Cloud and keep the model's original scikit-learn version.")
    st.stop()

catalogue = B["catalogue"].copy()
interactions = B["interactions"]
X_content, X_ui = B["X_content"], B["X_ui"]
course_ids, course_to_idx = B["course_ids"], B["course_to_idx"]
user_to_idx, item_to_idx, cf_nn = B["user_to_idx"], B["item_to_idx"], B["cf_nn"]
needed = {"course_id","course_name","instructor","course_duration_hours","certification_offered","difficulty_level","course_price","study_material_available","rating","popularity","fallback_score"}
missing = needed.difference(catalogue.columns)
if missing:
    st.error("Catalogue is missing columns: " + ", ".join(sorted(missing)))
    st.stop()
catalogue["course_id"] = pd.to_numeric(catalogue.course_id, errors="coerce")
catalogue = catalogue.dropna(subset=["course_id"]).copy()
catalogue["course_id"] = catalogue.course_id.astype(int)
for col in ["course_duration_hours","course_price","rating","popularity","fallback_score"]:
    catalogue[col] = pd.to_numeric(catalogue[col], errors="coerce").fillna(0)

def collaborative(user_id, top_n=60):
    if user_id not in user_to_idx:
        return pd.DataFrame(columns=["course_id","cf_score"])
    profile = X_ui.getrow(user_to_idx[user_id])
    if profile.nnz == 0:
        return pd.DataFrame(columns=["course_id","cf_score"])
    scores = np.zeros(X_ui.shape[1], dtype=float)
    n_neighbors = min(31, X_ui.shape[1])
    for item_idx, strength in zip(profile.indices, profile.data):
        distances, neighbors = cf_nn.kneighbors(X_ui.T.getrow(item_idx), n_neighbors=n_neighbors)
        for distance, neighbor_idx in zip(distances.ravel(), neighbors.ravel()):
            if neighbor_idx != item_idx:
                scores[neighbor_idx] += float(strength) * max(0.0, 1.0-float(distance))
    scores[profile.indices] = -1
    order = np.argsort(scores)[::-1]
    ids = [int(B["item_ids"][i]) for i in order if scores[i] > 0][:top_n]
    return pd.DataFrame({"course_id":ids,"cf_score":[scores[item_to_idx[x]] for x in ids]})

def content_recommendations(user_id, top_n=60):
    history = interactions[interactions.user_id == user_id]
    if history.empty:
        return pd.DataFrame(columns=["course_id","content_score"])
    profile = np.zeros(X_content.shape[1], dtype=float)
    total = 0.0
    for record in history.itertuples():
        idx = course_to_idx.get(int(record.course_id))
        if idx is not None:
            weight = float(record.preference_strength)
            profile += X_content.getrow(idx).toarray().ravel() * weight
            total += weight
    if total <= 0:
        return pd.DataFrame(columns=["course_id","content_score"])
    scores = np.asarray(X_content @ (profile/total)).ravel()
    seen = set(history.course_id.astype(int))
    order = np.argsort(scores)[::-1]
    ids = [int(course_ids[i]) for i in order if int(course_ids[i]) not in seen][:top_n]
    return pd.DataFrame({"course_id":ids,"content_score":[scores[course_to_idx[x]] for x in ids]})

def recommend(user_id=None, title="All course titles", difficulty="All levels", certificate="Any", max_price=None, top_n=8):
    if user_id is not None and user_id in user_to_idx:
        scores = catalogue[["course_id"]].copy()
        cf, cb = collaborative(user_id), content_recommendations(user_id)
        if not cf.empty and cf.cf_score.max() > 0:
            cf["cf_score"] /= cf.cf_score.max()
        if not cb.empty and cb.content_score.max() > 0:
            cb["content_score"] /= cb.content_score.max()
        scores = scores.merge(cf,on="course_id",how="left").merge(cb,on="course_id",how="left")
        scores[["cf_score","content_score"]] = scores[["cf_score","content_score"]].fillna(0)
        pop = catalogue[["course_id","fallback_score"]].rename(columns={"fallback_score":"pop_score"})
        if pop.pop_score.max() > 0:
            pop["pop_score"] /= pop.pop_score.max()
        scores = scores.merge(pop,on="course_id",how="left")
        scores["pop_score"] = scores.pop_score.fillna(0)
        scores["score"] = .50*scores.cf_score + .35*scores.content_score + .15*scores.pop_score
        seen = set(interactions.loc[interactions.user_id == user_id,"course_id"].astype(int))
        scores = scores[~scores.course_id.isin(seen)]
        result = scores.merge(catalogue,on="course_id",how="left")
    else:
        result = catalogue.copy()
        result["score"] = result.fallback_score
    if title != "All course titles":
        result = result[result.course_name == title]
    if difficulty != "All levels":
        result = result[result.difficulty_level == difficulty]
    if certificate != "Any":
        result = result[result.certification_offered.astype(str) == certificate]
    if max_price is not None:
        result = result[result.course_price <= max_price]
    return result.sort_values(["score","rating","popularity"],ascending=False).head(top_n)

with st.sidebar:
    st.markdown("## Your learning profile")
    mode = st.radio("Learner type",["New learner","Existing learner"])
    learner_id = None
    if mode == "Existing learner":
        raw_id = st.text_input("Learner ID",placeholder="Enter numeric learner ID")
        if raw_id.strip():
            try:
                learner_id = int(raw_id.strip())
            except ValueError:
                st.error("Learner ID must contain numbers only.")
    st.divider()
    st.markdown("## Refine results")
    titles = ["All course titles"] + sorted(catalogue.course_name.dropna().astype(str).unique().tolist())
    title = st.selectbox("Course title",titles)
    levels = ["All levels"] + sorted(catalogue.difficulty_level.dropna().astype(str).unique().tolist())
    difficulty = st.selectbox("Difficulty",levels)
    certificates = ["Any"] + sorted(catalogue.certification_offered.dropna().astype(str).unique().tolist())
    certificate = st.selectbox("Certification",certificates)
    pmin, pmax = float(max(0,catalogue.course_price.min())), float(catalogue.course_price.max())
    max_price = st.slider("Maximum price",pmin,pmax,pmax,step=max(1.0,round((pmax-pmin)/100,2)),format="%.0f") if pmax > pmin else pmax
    top_n = st.slider("Number of recommendations",3,20,8)
    st.caption("Filters update the results automatically.")

if mode == "Existing learner" and learner_id is not None and learner_id not in user_to_idx:
    st.warning("Learner ID not found. Showing new-learner results instead.")
    learner_id = None
if mode == "Existing learner" and learner_id is None:
    st.info("Enter a valid learner ID in the sidebar to personalize recommendations. Popular courses are shown meanwhile.")

results = recommend(learner_id,title,difficulty,certificate,max_price,top_n)
total_courses, total_learners = catalogue.course_id.nunique(), interactions.user_id.nunique()
m1,m2,m3,m4 = st.columns(4)
m1.metric("Courses available",f"{total_courses:,}")
m2.metric("Learners represented",f"{total_learners:,}")
m3.metric("Average rating",f"{catalogue.rating.mean():.2f}/5")
m4.metric("Matching courses",f"{len(results):,}")

tab1,tab2,tab3,tab4 = st.tabs(["✨ Recommendations","📚 Explore catalogue","📊 Model evaluation","ℹ️ About"])
with tab1:
    st.subheader("Your personalized picks" if learner_id is not None else "Popular courses to get started")
    st.caption("Known learners: collaborative (50%), content-based (35%) and popularity (15%) ranking. New learners: catalogue fallback ranking.")
    if results.empty:
        st.info("No courses match these filters. Broaden the title, difficulty, certificate or price selection.")
    for _, row in results.iterrows():
        with st.container(border=True):
            left,right = st.columns([5,1])
            with left:
                st.markdown(f"### {row.course_name}")
                st.markdown(f"<span class='meta'>Course #{int(row.course_id)} · {row.instructor} · {row.difficulty_level}</span>",unsafe_allow_html=True)
                st.write(f"⏱️ {row.course_duration_hours:.1f} hours  ·  ⭐ {row.rating:.2f}/5  ·  💳 {row.course_price:,.2f}")
                st.write(f"Certificate: **{row.certification_offered}**  ·  Study materials: **{row.study_material_available}**")
                reason = "Based on your recorded learning history and course-feature similarity." if learner_id is not None else "A popular starting point based on the catalogue fallback ranking."
                st.markdown(f"<div class='reason'>{reason}</div>",unsafe_allow_html=True)
            with right:
                st.metric("Popularity",f"{int(row.popularity):,}")
                st.metric("Rank score",f"{float(row.score):.3f}")
with tab2:
    st.subheader("Course catalogue")
    search = st.text_input("Search course title or instructor",placeholder="Try data, design, cybersecurity…")
    view = catalogue.copy()
    if search.strip():
        mask = view.course_name.astype(str).str.contains(search,case=False,na=False) | view.instructor.astype(str).str.contains(search,case=False,na=False)
        view = view[mask]
    st.dataframe(view[["course_id","course_name","instructor","difficulty_level","course_duration_hours","course_price","certification_offered","rating","popularity"]].sort_values(["rating","popularity"],ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Download filtered catalogue",view.to_csv(index=False).encode("utf-8"),"course_catalogue_filtered.csv","text/csv")
with tab3:
    st.subheader("Offline recommendation evaluation")
    if METRICS.exists():
        try:
            metrics = load_metrics(str(METRICS),METRICS.stat().st_mtime)
            st.caption("Precomputed offline evaluation results; these are not live performance measurements.")
            st.dataframe(metrics,use_container_width=True,hide_index=True)
            if {"Model","K","NDCG@K"}.issubset(metrics.columns):
                st.markdown("#### NDCG@K by recommendation method")
                st.line_chart(metrics.pivot(index="K",columns="Model",values="NDCG@K"))
        except Exception as exc:
            st.warning(f"Could not read evaluation metrics: {exc}")
    else:
        st.info("Add evaluation_metrics.csv to the repository root to display offline metrics.")
with tab4:
    st.subheader("How recommendations work")
    st.markdown("""
**Existing learner — hybrid ranking**
- Collaborative filtering finds patterns across learner-course interactions.
- Content-based filtering compares course features with the learner's interaction history.
- A popularity fallback supports ranking when personalized signals are sparse.
- Weighted signals: 50% collaborative, 35% content and 15% popularity.

**New learner — popularity fallback**
- Learners without recorded history receive a ranked starting list from the catalogue fallback score.
- Filters narrow courses by title, difficulty, certification and price.

**Interpretation:** Rank scores are relative ranking signals, not probabilities, guarantees or predicted grades.
""")
    st.write({"Courses":int(total_courses),"Learners":int(total_learners),"Interactions":int(len(interactions)),"Catalogue fields":int(len(catalogue.columns))})
st.divider()
st.caption("Course Compass · Built with Streamlit, Pandas, NumPy, SciPy and Scikit-learn.")
