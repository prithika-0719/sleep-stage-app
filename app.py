import os, re, json
import numpy as np, pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             precision_score, recall_score)

st.set_page_config(page_title="SleepStager", page_icon="😴", layout="wide")

NAMES = ["Wake", "N1", "N2", "N3", "REM"]
EPOCH_MIN = 0.5                                   # one epoch = 30 seconds
HERE = os.path.dirname(os.path.abspath(__file__))
def P(*a): return os.path.join(HERE, *[x for x in a if x != "assets"])
SUFFIX = re.compile(r"_(m(5|15|45|135)|s(15|45))$")

@st.cache_resource
def load_model():
    obj = joblib.load(P("model.pkl"))
    return obj["model"], list(obj["features"])

@st.cache_data
def load_cv():
    f = P("cv_results.pkl")
    if not os.path.exists(f):
        return None
    y, p, pr, g = joblib.load(f)
    tag = ""
    if os.path.exists(P("meta.json")):
        tag = json.load(open(P("meta.json"))).get("cv_tag", "")
    return np.asarray(y), np.asarray(p), np.asarray(pr), np.asarray(g), tag

model, feats = load_model()
cv = load_cv()

# ---------------------------------------------------------------- helpers
def build_features(df, feats):
    """Use engineered columns if present, otherwise build the rolling features."""
    if all(c in df.columns for c in feats):
        return df[feats].replace([np.inf, -np.inf], np.nan), "Engineered features found - used as they are."
    orig = [c for c in feats if not SUFFIX.search(c)]
    miss = [c for c in orig if c not in df.columns]
    if miss:
        return None, f"{len(miss)} required columns are missing, for example: {miss[:6]}"
    base = sorted({SUFFIX.sub("", c) for c in feats if SUFFIX.search(c)})
    d = df[orig].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    new = {}
    for w in (5, 15, 45, 135):
        r = d[base].rolling(w, center=True, min_periods=1).mean()
        for c in base:
            new[f"{c}_m{w}"] = r[c]
    for w in (15, 45):
        r = d[base].rolling(w, center=True, min_periods=2).std()
        for c in base:
            new[f"{c}_s{w}"] = r[c]
    X = pd.concat([d, pd.DataFrame(new)], axis=1)[feats]
    return X, f"Built {len(new)} rolling context features from {len(orig)} raw columns."

def sleep_metrics(stage):
    s = np.asarray(stage).astype(int)
    n = len(s)
    asleep = s != 0
    tib, tst = n * EPOCH_MIN, asleep.sum() * EPOCH_MIN
    if asleep.any():
        onset = int(np.argmax(asleep))
        sol, waso = onset * EPOCH_MIN, (s[onset:] == 0).sum() * EPOCH_MIN
    else:
        sol = waso = None
    pct = {NAMES[i]: (s == i).sum() / max(asleep.sum(), 1) * 100 for i in range(1, 5)}
    return {"tib": tib, "tst": tst, "eff": tst / tib * 100 if tib else 0.0,
            "sol": sol, "waso": waso, "trans": int((s[1:] != s[:-1]).sum()), "pct": pct}

def fmt(v, unit=" min"):
    return "n/a" if v is None else f"{v:.0f}{unit}"

def metric_cards(m):
    a = st.columns(5)
    a[0].metric("Time in bed", fmt(m["tib"]))
    a[1].metric("Total sleep time", fmt(m["tst"]))
    a[2].metric("Sleep efficiency", f"{m['eff']:.1f}%")
    a[3].metric("Sleep onset", fmt(m["sol"]))
    a[4].metric("Wake after onset", fmt(m["waso"]))
    b = st.columns(5)
    for i, n in enumerate(["N1", "N2", "N3", "REM"]):
        b[i].metric(f"{n} (% of sleep)", f"{m['pct'][n]:.1f}%")
    b[4].metric("Stage changes", f"{m['trans']}")

def hypno_fig(curves, title):
    level = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}        # Wake on top, N3 at the bottom
    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 3.2))
        for label, stage, color in curves:
            y = np.array([level[int(v)] for v in stage])
            ax.step(np.arange(len(y)) * EPOCH_MIN / 60, y, where="post", lw=1.4,
                    label=label, color=color)
        ax.set_yticks(range(5))
        ax.set_yticklabels(["N3", "N2", "N1", "REM", "Wake"])
        ax.set_xlabel("Time (hours)")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        if len(curves) > 1:
            ax.legend(loc="upper right")
        fig.tight_layout()
    return fig

def show_image(title, names):
    for f in names:
        fp = P("assets", f)
        if os.path.exists(fp):
            st.subheader(title)
            st.image(fp, use_container_width=True)
            return
    st.info(f"{title}: not available.")

# --------------------------------------------------------------- navigation
st.sidebar.title("😴 SleepStager")
page = st.sidebar.radio("Menu", ["🏠 Home", "🌙 Analyze a night", "🔍 Validated results",
                                 "📊 Model & clusters", "ℹ️ About"])
st.sidebar.caption("Gradient Boosting | Wake, N1, N2, N3, REM")
st.sidebar.caption("Research prototype - not a medical device.")

# --------------------------------------------------------------------- Home
if page == "🏠 Home":
    st.title("😴 SleepStager")
    st.subheader("Sleep stage classification from minimal wearable-sensor features")
    c = st.columns(3)
    c[0].markdown("### 1. Upload\nOne night of per-epoch (30 s) feature rows, in time order.")
    c[1].markdown("### 2. Classify\nGradient Boosting labels every epoch: Wake, N1, N2, N3 or REM.")
    c[2].markdown("### 3. Review\nHypnogram, sleep report and downloadable results.")
    if cv is not None:
        y, p, pr, g, tag = cv
        st.markdown(f"#### Validated performance ({tag}, subject-wise 5-fold cross-validation)")
        k = st.columns(4)
        k[0].metric("Accuracy", f"{accuracy_score(y, p)*100:.2f}%")
        k[1].metric("Macro F1", f"{f1_score(y, p, average='macro', zero_division=0):.4f}")
        k[2].metric("Cohen's kappa", f"{cohen_kappa_score(y, p):.4f}")
        k[3].metric("Subjects", f"{len(np.unique(g))}")
        st.caption("Every prediction comes from a model that never saw that subject.")

# ---------------------------------------------------------- Analyze a night
elif page == "🌙 Analyze a night":
    st.title("🌙 Analyze a night of sleep")
    st.write("Upload a CSV with one row per 30-second epoch, in time order, containing the "
             "feature columns (the app builds the rolling context features itself).")
    up = st.file_uploader("CSV file", type=["csv"])
    demo = st.checkbox("Use the demo night (taken from the training data - demonstration only)")
    df = None
    if up is not None:
        df = pd.read_csv(up)
    elif demo and os.path.exists(P("assets", "sample_night.csv")):
        df = pd.read_csv(P("assets", "sample_night.csv"))
    if df is not None:
        if len(df) < 60:
            st.warning("Very short recording: the context features need a longer stretch of data.")
        X, msg = build_features(df, feats)
        if X is None:
            st.error(msg)
        else:
            st.caption(msg)
            proba = model.predict_proba(X)
            pred = proba.argmax(1)
            m = sleep_metrics(pred)
            st.pyplot(hypno_fig([("Predicted", pred, "#6C8CFF")], "Predicted hypnogram"))
            metric_cards(m)
            mins = pd.Series({n: (pred == i).sum() * EPOCH_MIN for i, n in enumerate(NAMES)})
            st.subheader("Minutes in each stage")
            st.bar_chart(mins)
            epochs = pd.DataFrame({"epoch": np.arange(len(pred)),
                                   "time_hours": np.arange(len(pred)) * EPOCH_MIN / 60,
                                   "stage": [NAMES[i] for i in pred]})
            epochs = pd.concat([epochs, pd.DataFrame(proba, columns=[f"P({n})" for n in NAMES]).round(4)], axis=1)
            summary = pd.DataFrame([("Time in bed (min)", m["tib"]), ("Total sleep time (min)", m["tst"]),
                                    ("Sleep efficiency (%)", round(m["eff"], 1)),
                                    ("Sleep onset (min)", m["sol"]), ("Wake after onset (min)", m["waso"]),
                                    ("Stage changes", m["trans"])] +
                                   [(f"{n} (% of sleep)", round(v, 1)) for n, v in m["pct"].items()],
                                   columns=["Measure", "Value"])
            d1, d2 = st.columns(2)
            d1.download_button("Download epoch predictions", epochs.to_csv(index=False), "epoch_predictions.csv")
            d2.download_button("Download sleep report", summary.to_csv(index=False), "sleep_report.csv")
            with st.expander("Show epoch table"):
                st.dataframe(epochs, use_container_width=True)
            st.caption("Sleep efficiency and wake time depend on how the recording is trimmed. "
                       "The model uses neighbouring epochs, so this is an offline analysis, not real-time.")

# ------------------------------------------------------- Validated results
elif page == "🔍 Validated results":
    st.title("🔍 Validated results by subject")
    if cv is None:
        st.warning("No validation results found.")
    else:
        y, p, pr, g, tag = cv
        st.caption(f"{tag}: each subject was predicted by a model trained on the other subjects.")
        sub = st.selectbox("Subject", sorted(np.unique(g)))
        mk = g == sub
        ys, ps = y[mk], p[mk]
        st.metric("Accuracy for this subject", f"{accuracy_score(ys, ps)*100:.2f}%")
        st.pyplot(hypno_fig([("Expert labels", ys, "#B0B8C4"), ("Model prediction", ps, "#6C8CFF")],
                            "True vs predicted hypnogram"))
        mt, mp = sleep_metrics(ys), sleep_metrics(ps)
        rows = [("Total sleep time (min)", mt["tst"], mp["tst"]),
                ("Sleep efficiency (%)", mt["eff"], mp["eff"]),
                ("Sleep onset (min)", mt["sol"], mp["sol"]),
                ("Wake after onset (min)", mt["waso"], mp["waso"]),
                ("Stage changes", mt["trans"], mp["trans"])] + \
               [(f"{n} (% of sleep)", mt["pct"][n], mp["pct"][n]) for n in ["N1", "N2", "N3", "REM"]]
        st.dataframe(pd.DataFrame(rows, columns=["Measure", "Expert labels", "Model prediction"]).round(1),
                     use_container_width=True, hide_index=True)
        st.caption("Rows with invalid labels were removed from the data, so the time axis is approximate.")

# --------------------------------------------------------- Model & clusters
elif page == "📊 Model & clusters":
    st.title("📊 Model performance and clusters")
    t1, t2, t3 = st.tabs(["Metrics", "Confusion matrix & ROC", "K-Means clusters"])
    with t1:
        if cv is None:
            st.warning("No validation results found.")
        else:
            y, p, pr, g, tag = cv
            k = st.columns(5)
            k[0].metric("Accuracy", f"{accuracy_score(y, p)*100:.2f}%")
            k[1].metric("Macro precision", f"{precision_score(y, p, average='macro', zero_division=0):.4f}")
            k[2].metric("Macro recall", f"{recall_score(y, p, average='macro', zero_division=0):.4f}")
            k[3].metric("Macro F1", f"{f1_score(y, p, average='macro', zero_division=0):.4f}")
            k[4].metric("Cohen's kappa", f"{cohen_kappa_score(y, p):.4f}")
            st.dataframe(pd.DataFrame({
                "Stage": NAMES,
                "Precision": precision_score(y, p, labels=range(5), average=None, zero_division=0),
                "Recall": recall_score(y, p, labels=range(5), average=None, zero_division=0),
                "F1": f1_score(y, p, labels=range(5), average=None, zero_division=0),
                "Epochs": [int((y == i).sum()) for i in range(5)]}).round(4),
                use_container_width=True, hide_index=True)
            st.caption("Wake is about 68% of the data, so accuracy looks high. Macro F1 and kappa are fairer.")
            st.subheader("Comparison with other algorithms")
            comp = pd.DataFrame([
                ("Gradient Boosting (this app)", round(accuracy_score(y, p) * 100, 2),
                 round(f1_score(y, p, average="macro"), 4), round(cohen_kappa_score(y, p), 4),
                 "Subject-wise 5-fold CV, all rows"),
                ("XGBoost", 91.99, 0.7590, 0.8412, "Recorded result - protocol to verify"),
                ("Random Forest", 91.73, 0.7262, 0.8337, "Recorded result - protocol to verify"),
                ("SVM (baseline)", 91.39, 0.7546, 0.8299, "Subject-wise 5-fold CV, 13,625-row sample")],
                columns=["Algorithm", "Accuracy (%)", "Macro F1", "Kappa", "Validation"])
            st.dataframe(comp.sort_values("Accuracy (%)", ascending=False),
                         use_container_width=True, hide_index=True)
            st.caption("Not a fully controlled comparison: differences are small compared with "
                       "subject-to-subject variation.")
    with t2:
        show_image("Confusion matrix", ["gb_final_confusion_matrix.png", "gb_confusion_matrix.png"])
        show_image("Combined ROC curve", ["gb_final_roc_combined.png", "gb_roc_combined.png", "gb_auc_roc_curve.png"])
        show_image("Individual ROC curves", ["gb_final_roc_individual.png", "gb_roc_individual.png"])
    with t3:
        show_image("K-Means elbow plot", ["gb_kmeans_elbow.png"])
        show_image("K-Means clusters (PCA 2D)", ["gb_kmeans_clusters.png"])
        show_image("Correlation heatmap", ["gb_correlation_heatmap.png"])
        if os.path.exists(P("assets", "gb_kmeans_scores.csv")):
            st.dataframe(pd.read_csv(P("assets", "gb_kmeans_scores.csv")).round(4),
                         use_container_width=True, hide_index=True)
        st.caption("K-Means is unsupervised. It explores the feature space and is not a classifier.")

# -------------------------------------------------------------------- About
else:
    st.title("ℹ️ About")
    st.markdown("""
**Goal:** classify sleep into five stages (Wake, N1, N2, N3, REM) from extracted features of
minimal wearable-style sensor data.

**Data:** Sleep-EDF features, 83,001 records, 10 subjects. Rows with stage -1 were removed
(81,747 remain). Original stages 3 and 4 were merged into N3.

**Features:** rolling means (windows 5, 15, 45, 135) and rolling standard deviations
(windows 15, 45) of 28 base features, computed per subject, plus the original features (255 in total).

**Model:** Gradient Boosting (scikit-learn HistGradientBoosting) with median imputation,
standard scaling and balanced class weights.

**Evaluation:** 5-fold GroupKFold, so no subject appears in both training and validation.

**Limitations**
- Rolling windows are centered, so they use neighbouring epochs, including future ones. The app is an
  offline analysis tool, not a real-time monitor.
- Accuracy is inflated by the large Wake class; macro F1 and kappa are fairer.
- Trained on 10 subjects from one dataset, so it may not generalise to other devices.
- Research prototype, not a medical device.
""")
