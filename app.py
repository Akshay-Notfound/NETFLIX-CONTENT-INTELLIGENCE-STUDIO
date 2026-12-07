import html
import os
import re
import string
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="NETFLIX STUDIO ML • Content Intelligence & Clustering",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

NETFLIX_RED = "#E50914"
NETFLIX_CRIMSON = "#B20710"
NETFLIX_GREEN = "#46D369"
BG_DARK = "#09090B"
SURFACE_BG = "rgba(22, 22, 28, 0.78)"
BORDER_SUBTLE = "rgba(255, 255, 255, 0.09)"
TEXT_PRIMARY = "#F5F5F1"
TEXT_MUTED = "#A1A1AA"

PALETTE_CINEMA = [
    "#E50914", "#38BDF8", "#F59E0B", "#10B981", "#A855F7",
    "#F43F5E", "#14B8A6", "#FB923C", "#818CF8", "#22D3EE",
    "#EC4899", "#84CC16",
]

# =============================================================================
# ULTRA-REALISTIC NETFLIX STUDIO CSS & GLASSMORPHISM THEME
# =============================================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        /* Global Canvas */
        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(229, 9, 20, 0.16) 0%, transparent 36%),
                radial-gradient(circle at 88% 15%, rgba(56, 189, 248, 0.08) 0%, transparent 32%),
                linear-gradient(180deg, #09090B 0%, #0D0D12 50%, #09090B 100%);
            color: #F5F5F1;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Hide default Streamlit chrome clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: rgba(9, 9, 11, 0.65);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }

        /* Custom Scrollbar */
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: #09090B; }
        ::-webkit-scrollbar-thumb { background: #2D2D38; border-radius: 99px; }
        ::-webkit-scrollbar-thumb:hover { background: #E50914; }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101015 0%, #0A0A0E 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 6px;
        }
        section[data-testid="stSidebar"] .stRadio label {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 10px;
            padding: 10px 12px !important;
            transition: all 0.2s ease;
            width: 100%;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(229, 9, 20, 0.12);
            border-color: rgba(229, 9, 20, 0.45);
            transform: translateX(2px);
        }

        /* Netflix Brand Logo */
        .nf-logo-wrap {
            padding: 6px 0 14px 0;
            border-bottom: 1px solid rgba(255,255,255,0.08);
            margin-bottom: 14px;
        }
        .nf-logo {
            font-family: 'Bebas Neue', sans-serif;
            font-size: 2.6rem;
            letter-spacing: 3px;
            color: #E50914;
            line-height: 1;
            text-shadow: 0 0 24px rgba(229, 9, 20, 0.45);
        }
        .nf-sublogo {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.18em;
            color: #A1A1AA;
            font-weight: 700;
            margin-top: 2px;
        }

        /* Cinematic Hero Banner */
        .hero-banner {
            position: relative;
            overflow: hidden;
            background:
                linear-gradient(110deg, rgba(16, 16, 22, 0.96) 0%, rgba(28, 12, 16, 0.88) 58%, rgba(229, 9, 20, 0.22) 100%);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 16px;
            padding: 26px 30px;
            margin-bottom: 22px;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(229, 9, 20, 0.16);
            border: 1px solid rgba(229, 9, 20, 0.45);
            color: #FF6B73;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #46D369;
            box-shadow: 0 0 10px #46D369;
            display: inline-block;
        }
        .hero-title {
            font-family: 'Bebas Neue', sans-serif;
            font-size: 2.55rem;
            letter-spacing: 1.5px;
            color: #FFFFFF;
            margin: 0;
            line-height: 1.05;
        }
        .hero-desc {
            color: #D4D4D8;
            font-size: 0.96rem;
            margin: 8px 0 0 0;
            max-width: 860px;
            line-height: 1.55;
        }

        /* Glassmorphic KPI Cards */
        .kpi-glass {
            background: linear-gradient(160deg, rgba(30, 30, 38, 0.82) 0%, rgba(16, 16, 22, 0.92) 100%);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-top: 2px solid rgba(229, 9, 20, 0.85);
            border-radius: 14px;
            padding: 16px 18px;
            margin-bottom: 12px;
            min-height: 118px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        }
        .kpi-glass:hover {
            transform: translateY(-3px);
            border-color: rgba(229, 9, 20, 0.65);
            box-shadow: 0 14px 34px rgba(229, 9, 20, 0.14);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }
        .kpi-label {
            color: #A1A1AA;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
        }
        .kpi-icon {
            font-size: 1.05rem;
            opacity: 0.9;
        }
        .kpi-value {
            color: #FFFFFF;
            font-size: clamp(1.15rem, 1.45vw, 1.75rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.15;
            overflow-wrap: anywhere;
        }
        .kpi-delta {
            color: #46D369;
            font-size: 0.79rem;
            font-weight: 600;
            margin-top: 6px;
        }

        /* Chart & Content Glass Panels */
        .glass-panel {
            background: rgba(20, 20, 26, 0.78);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 16px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }

        /* Netflix Poster / Title Showcase Cards */
        .poster-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 16px;
            margin-top: 10px;
            margin-bottom: 18px;
        }
        .poster-card {
            background: linear-gradient(170deg, #1B1B24 0%, #111116 100%);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.4);
        }
        .poster-card:hover {
            transform: translateY(-5px) scale(1.01);
            border-color: rgba(229, 9, 20, 0.75);
            box-shadow: 0 18px 40px rgba(229, 9, 20, 0.20);
        }
        .poster-top {
            padding: 14px 16px 12px 16px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.07);
            position: relative;
        }
        .poster-match {
            font-size: 0.78rem;
            font-weight: 800;
            color: #46D369;
            letter-spacing: 0.03em;
        }
        .poster-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 5px 0 6px 0;
            line-height: 1.25;
        }
        .poster-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            align-items: center;
            font-size: 0.74rem;
            color: #D4D4D8;
        }
        .tag-red {
            background: rgba(229, 9, 20, 0.22);
            border: 1px solid rgba(229, 9, 20, 0.55);
            color: #FF8086;
            padding: 2px 8px;
            border-radius: 6px;
            font-weight: 700;
            font-size: 0.70rem;
            text-transform: uppercase;
        }
        .tag-dark {
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.12);
            color: #E4E4E7;
            padding: 2px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.70rem;
        }
        .poster-body {
            padding: 12px 16px 15px 16px;
            font-size: 0.82rem;
            color: #B4B4BE;
            line-height: 1.48;
        }
        .poster-genre {
            color: #E4E4E7;
            font-size: 0.76rem;
            font-weight: 600;
            margin-bottom: 6px;
        }

        /* Primary CTA Buttons */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button {
            background: linear-gradient(135deg, #E50914 0%, #B20710 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            letter-spacing: 0.03em !important;
            padding: 0.6rem 1.4rem !important;
            box-shadow: 0 8px 20px rgba(229, 9, 20, 0.35) !important;
            transition: all 0.2s ease !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 26px rgba(229, 9, 20, 0.52) !important;
        }

        /* Tabs Polish */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255,255,255,0.03);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.07);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #A1A1AA;
            font-weight: 600;
            padding: 8px 16px;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(229, 9, 20, 0.22) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(229, 9, 20, 0.5) !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# TEXT PREPROCESSING PIPELINE (IDENTICAL TO NOTEBOOK)
# =============================================================================
CONTRACTION_MAP = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "he's": "he is", "i'm": "i am",
    "i've": "i have", "isn't": "is not", "it's": "it is", "let's": "let us",
    "mustn't": "must not", "shan't": "shall not", "she's": "she is", "shouldn't": "should not",
    "that's": "that is", "there's": "there is", "they're": "they are", "they've": "they have",
    "wasn't": "was not", "we're": "we are", "we've": "we have", "weren't": "were not",
    "what's": "what is", "who's": "who is", "won't": "will not", "wouldn't": "would not",
    "you're": "you are", "you've": "you have", "'s": "", "'re": " are", "'ve": " have",
    "'ll": " will", "n't": " not",
}
_CONTRACTION_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(CONTRACTION_MAP, key=len, reverse=True)),
    flags=re.IGNORECASE,
)
_PUNCT_TRANS = str.maketrans(string.punctuation, " " * len(string.punctuation))
CUSTOM_STOPWORDS = set(ENGLISH_STOP_WORDS).union({
    "movie", "movies", "tv", "show", "shows", "season", "seasons",
    "film", "series", "unknown", "new", "year", "years", "life", "man", "woman",
})
REPHRASE_MAP = {
    "sci fi": "scifi", "docuseries": "documentary", "documentaries": "documentary",
    "dramas": "drama", "comedies": "comedy", "thrillers": "thriller",
    "mysteries": "mystery", "romances": "romance", "romantic": "romance",
    "animations": "animation", "anime": "animation", "stand up": "standup",
    "united states": "usa", "united kingdom": "uk",
}
_REPHRASE_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in REPHRASE_MAP) + r")\b")
IRREGULAR_LEMMAS = {
    "children": "child", "families": "family", "stories": "story", "lives": "life",
    "movies": "movie", "series": "series", "mysteries": "mystery", "documentaries": "documentary",
    "comedies": "comedy", "men": "man", "women": "woman", "people": "person",
}


def normalize_token(tok: str) -> str:
    if tok in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[tok]
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith("ing"):
        base = tok[:-3]
        return base[:-1] if len(base) > 3 and base[-1] == base[-2] else base
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def preprocess_text(raw_text: str) -> str:
    txt = _CONTRACTION_RE.sub(lambda m: CONTRACTION_MAP.get(m.group(0).lower(), m.group(0)), raw_text)
    txt = txt.lower().translate(_PUNCT_TRANS)
    txt = re.sub(r"http\S+|www\.\S+", " ", txt)
    txt = re.sub(r"\b\w*\d\w*\b", " ", txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    txt = " ".join(w for w in txt.split() if w not in CUSTOM_STOPWORDS and len(w) > 1)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = _REPHRASE_RE.sub(lambda m: REPHRASE_MAP[m.group(0)], txt)
    return " ".join(normalize_token(t) for t in txt.split())


SEGMENT_METADATA = {
    0: ("International Rom-Coms & Dramas", "Cross-promote Bollywood & international romantic comedies during festive periods with localized subtitles.", "#F43F5E"),
    1: ("Independent & International Dramas", "Curate 'Critically Acclaimed Indie Cinema' shelves and acquire festival winners to retain cinephiles.", "#A855F7"),
    2: ("Global & Teen/Adult Social Dramas", "Target young-adult regional subscribers with localized coming-of-age and social dramas.", "#FB923C"),
    3: ("Documentaries & Investigative Series", "Anchor non-fiction hubs; pair 80-min weekday docs with multi-part investigative series.", "#38BDF8"),
    4: ("Action & Adventure Blockbusters", "Promote high-octane action thrillers and international franchise sequels to weekend film viewers.", "#E50914"),
    5: ("Horror, Mystery & Sci-Fi Thrillers", "Drive autumn/Halloween tentpoles and sci-fi fan retention around high-concept thrillers.", "#EC4899"),
    6: ("Stand-Up Comedy & Talk Specials", "High-margin original comedy specials ideal for 60-minute quick-watch weeknight sessions.", "#F59E0B"),
    7: ("Music, Musicals & Concert Films", "Tie promotions to live music tours, cultural music spotlights, and soundtrack launches.", "#22D3EE"),
    8: ("Kids' TV & Animated Series", "Strengthen Kids Profile retention with multi-season educational and animated franchises.", "#10B981"),
    9: ("Children & Family Feature Films", "Market weekend 'Family Movie Night' collections to compete directly with family streaming rivals.", "#84CC16"),
    10: ("Crime TV, Reality & Global Series", "Flagship binge-retention engine; prioritize multi-season renewals and K-Drama/crime localization.", "#818CF8"),
    11: ("Mainstream & Global Comedy-Dramas", "Broad-appeal feel-good carousel driving cross-household engagement.", "#14B8A6"),
}


# =============================================================================
# CACHED DATA & PIPELINE LOADER
# =============================================================================
@st.cache_resource(show_spinner="Initializing Netflix Studio ML Engine...")
def load_data_and_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv")
    model_path = os.path.join(base_dir, "netflix_clustering_pipeline.joblib")

    raw_df = pd.read_csv(csv_path)

    df = raw_df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    df["date_added_dt"] = pd.to_datetime(df["date_added"], errors="coerce")
    df["year_added"] = df["date_added_dt"].dt.year
    df["month_added"] = df["date_added_dt"].dt.month
    df["month_name_added"] = df["date_added_dt"].dt.month_name()
    df["day_of_week_added"] = df["date_added_dt"].dt.day_name()

    df["duration_num"] = df["duration"].str.extract(r"(\d+)", expand=False).astype(float)
    df["movie_duration_min"] = np.where(df["type"] == "Movie", df["duration_num"], np.nan)
    df["tv_seasons"] = np.where(df["type"] == "TV Show", df["duration_num"], np.nan)

    df["director"] = df["director"].fillna("Unknown")
    df["cast"] = df["cast"].fillna("Unknown")
    df["country"] = df["country"].fillna("Unknown")
    for ctype in df["type"].unique():
        mode_r = df.loc[df["type"] == ctype, "rating"].mode()[0]
        df.loc[(df["type"] == ctype) & (df["rating"].isna()), "rating"] = mode_r

    rating_tier_map = {
        "TV-MA": "Adults (17+)", "R": "Adults (17+)", "NC-17": "Adults (17+)",
        "TV-14": "Teens (13-16)", "PG-13": "Teens (13-16)",
        "TV-PG": "Kids & Family", "PG": "Kids & Family", "TV-G": "Kids & Family",
        "G": "Kids & Family", "TV-Y": "Kids & Family", "TV-Y7": "Kids & Family", "TV-Y7-FV": "Kids & Family",
        "NR": "Unrated / Other", "UR": "Unrated / Other",
    }
    df["rating_category"] = df["rating"].map(rating_tier_map).fillna("Unrated / Other")
    df["primary_country"] = df["country"].apply(lambda x: x.split(",")[0].strip() if x != "Unknown" else "Unknown")
    df["primary_genre"] = df["listed_in"].apply(lambda x: x.split(",")[0].strip())

    def build_corpus(row):
        top_cast = ", ".join(row["cast"].split(",")[:3]) if row["cast"] != "Unknown" else ""
        dir_txt = row["director"] if row["director"] != "Unknown" else ""
        cnt_txt = row["primary_country"] if row["primary_country"] != "Unknown" else ""
        parts = [
            str(row["listed_in"]), str(row["listed_in"]), str(row["description"]),
            str(row["type"]), str(row["rating_category"]), cnt_txt, dir_txt, top_cast,
        ]
        return " ".join(p for p in parts if p)

    df["clean_text"] = df.apply(build_corpus, axis=1).apply(preprocess_text)

    # Load pre-trained joblib bundle; if cross-version scikit-learn/numpy mismatch occurs
    # (e.g., on Streamlit Community Cloud), deterministically rebuild the exact pipeline.
    bundle = None
    if os.path.exists(model_path):
        try:
            bundle = joblib.load(model_path)
            X_tfidf = bundle["tfidf_vectorizer"].transform(df["clean_text"])
            X_svd = bundle["normalizer"].transform(bundle["svd_model"].transform(X_tfidf))
            df["Cluster"] = bundle["kmeans_model"].predict(X_svd)
        except Exception:
            bundle = None

    if bundle is None:
        tfidf_vec = TfidfVectorizer(
            max_features=4000, ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True
        )
        X_tfidf = tfidf_vec.fit_transform(df["clean_text"])
        svd = TruncatedSVD(n_components=25, random_state=42)
        norm = Normalizer(copy=False)
        X_svd = norm.fit_transform(svd.fit_transform(X_tfidf))
        km = KMeans(n_clusters=12, init="k-means++", n_init=20, max_iter=500, random_state=42)
        df["Cluster"] = km.fit_predict(X_svd)
        feat_names = np.array(tfidf_vec.get_feature_names_out())
        profiles = []
        for cl in sorted(df["Cluster"].unique()):
            sub = df[df["Cluster"] == cl]
            mean_vec = np.asarray(X_tfidf[sub.index.to_numpy()].mean(axis=0)).ravel()
            top_terms = ", ".join(feat_names[np.argsort(mean_vec)[::-1][:6]])
            top_c = sub[sub["primary_country"] != "Unknown"]["primary_country"].mode()
            profiles.append({
                "Cluster": cl,
                "Size": len(sub),
                "Share_%": round(len(sub) / len(df) * 100, 1),
                "TV_Show_%": round((sub["type"] == "TV Show").mean() * 100, 1),
                "Top_Primary_Genre": sub["primary_genre"].mode()[0],
                "Top_Country": top_c[0] if len(top_c) > 0 else "Mixed",
                "Mode_Rating": sub["rating"].mode()[0],
                "Top_TFIDF_Keywords": top_terms,
            })
        bundle = {
            "tfidf_vectorizer": tfidf_vec,
            "svd_model": svd,
            "normalizer": norm,
            "kmeans_model": km,
            "cluster_profiles": pd.DataFrame(profiles),
        }
    df["Segment_Name"] = df["Cluster"].map(lambda c: SEGMENT_METADATA[c][0])

    pca_2d = PCA(n_components=2, random_state=42)
    coords = pca_2d.fit_transform(X_svd)
    df["PCA_1"] = coords[:, 0]
    df["PCA_2"] = coords[:, 1]

    return df, X_svd, bundle


# =============================================================================
# UI COMPONENT HELPERS
# =============================================================================
def hero_banner(badge: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-pill"><span class="pulse-dot"></span> {html.escape(badge)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-desc">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, delta: str, icon: str = "⚡"):
    st.markdown(
        f"""
        <div class="kpi-glass">
            <div class="kpi-top">
                <span class="kpi-label">{html.escape(label)}</span>
                <span class="kpi-icon">{icon}</span>
            </div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-delta">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig, height: int = 410):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(16, 16, 22, 0.72)",
        plot_bgcolor="rgba(16, 16, 22, 0.35)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#E4E4E7", size=12),
        title=dict(font=dict(size=15, color="#FFFFFF"), x=0.02, y=0.95),
        height=height,
        margin=dict(l=22, r=22, t=54, b=24),
        hoverlabel=dict(bgcolor="#18181F", bordercolor="#E50914", font=dict(color="#FFFFFF")),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
    )
    return fig


def render_poster_cards(records: pd.DataFrame, show_similarity: bool = False):
    cards_html = ['<div class="poster-grid">']
    for _, row in records.iterrows():
        cl_id = int(row["Cluster"])
        accent = SEGMENT_METADATA[cl_id][2]
        title_esc = html.escape(str(row["title"]))
        type_esc = html.escape(str(row["type"]))
        country_esc = html.escape(str(row["primary_country"]))
        rating_esc = html.escape(str(row["rating"]))
        dur_esc = html.escape(str(row["duration"]))
        year_val = int(row["release_year"])
        genres_esc = html.escape(str(row["listed_in"]))
        desc_str = str(row["description"])
        desc_esc = html.escape(desc_str[:135] + ("..." if len(desc_str) > 135 else ""))
        seg_esc = html.escape(str(row["Segment_Name"]))

        if show_similarity and "Similarity" in row:
            sim_pct = float(row["Similarity"]) * 100
            match_html = f'<div class="poster-match">● {sim_pct:.1f}% Semantic Match</div>'
        else:
            match_html = f'<div class="poster-match" style="color:{accent};">● Cluster {cl_id}: {seg_esc}</div>'

        card_html = (
            f'<div class="poster-card" style="border-top: 3px solid {accent};">'
            f'<div class="poster-top" style="background: linear-gradient(135deg, {accent}22 0%, rgba(17,17,22,0.95) 85%);">'
            f"{match_html}"
            f'<div class="poster-title">{title_esc}</div>'
            f'<div class="poster-meta">'
            f'<span class="tag-red">{type_esc}</span>'
            f'<span class="tag-dark">{rating_esc}</span>'
            f"<span>{year_val}</span>"
            f"<span>• {dur_esc}</span>"
            f"<span>• {country_esc}</span>"
            f"</div></div>"
            f'<div class="poster-body">'
            f'<div class="poster-genre">{genres_esc}</div>'
            f"<div>{desc_esc}</div>"
            f"</div></div>"
        )
        cards_html.append(card_html)
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)


# =============================================================================
# LOAD DATA
# =============================================================================
try:
    df, X_svd, bundle = load_data_and_pipeline()
except FileNotFoundError as err:
    st.error(f"Required project file missing: {err}")
    st.stop()


# =============================================================================
# SIDEBAR NAVIGATION & LIVE FILTERS
# =============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="nf-logo-wrap">
            <div class="nf-logo">NETFLIX</div>
            <div class="nf-sublogo">Studio ML • Content Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Workspace View",
        [
            "📊 Executive Showcase",
            "🌍 Global & Format Shift",
            "🧠 Cluster Studio (12 AI Segments)",
            "🎯 More Like This Engine",
            "🔮 Live Title Classifier",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("#### 🎛️ Catalog Filters")
    type_filter = st.multiselect("Content Format", ["Movie", "TV Show"], default=["Movie", "TV Show"])
    tier_filter = st.multiselect(
        "Audience Maturity Tier",
        options=sorted(df["rating_category"].unique()),
        default=sorted(df["rating_category"].unique()),
    )
    year_min, year_max = int(df["release_year"].min()), int(df["release_year"].max())
    year_range = st.slider("Release Window", year_min, year_max, (2005, year_max))
    country_list = ["All Countries"] + (
        df[df["primary_country"] != "Unknown"]["primary_country"].value_counts().head(25).index.tolist()
    )
    country_pick = st.selectbox("Production Country", country_list)

    st.markdown("---")
    st.markdown(
        """
        <div class="glass-panel" style="padding:12px 14px; font-size:0.78rem;">
            <div style="color:#E50914; font-weight:800; letter-spacing:0.06em; margin-bottom:6px;">PIPELINE TELEMETRY</div>
            <div style="color:#D4D4D8;">Algorithm: <b>Tuned K-Means (k=12)</b></div>
            <div style="color:#D4D4D8;">Embedding: <b>TF-IDF + 25D SVD (L2)</b></div>
            <div style="color:#46D369;">Silhouette: <b>0.3090</b> • RF Fidelity: <b>99.4%</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


filtered_df = df[
    df["type"].isin(type_filter if type_filter else ["Movie", "TV Show"])
    & df["rating_category"].isin(tier_filter if tier_filter else df["rating_category"].unique())
    & df["release_year"].between(year_range[0], year_range[1])
].copy()
if country_pick != "All Countries":
    filtered_df = filtered_df[filtered_df["primary_country"] == country_pick]


# =============================================================================
# PAGE 1: EXECUTIVE SHOWCASE
# =============================================================================
if page == "📊 Executive Showcase":
    hero_banner(
        "Live Catalog Analytics • 7,787 Titles",
        "NETFLIX CONTENT INTELLIGENCE STUDIO",
        "Explore catalog dynamics, regional production hubs, format shifts toward serialized TV, and 12 unsupervised AI content segments engineered from plot synopses and creative metadata.",
    )

    if filtered_df.empty:
        st.warning("No titles match the selected filters. Adjust your sidebar filters.")
        st.stop()

    n_tot = len(filtered_df)
    mov_cnt = int((filtered_df["type"] == "Movie").sum())
    tv_cnt = int((filtered_df["type"] == "TV Show").sum())
    n_cntry = filtered_df[filtered_df["primary_country"] != "Unknown"]["primary_country"].nunique()
    med_yr = int(filtered_df["release_year"].median())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("Active Catalog", f"{n_tot:,}", f"{n_tot/len(df)*100:.1f}% of full library", "🎬")
    with c2:
        render_kpi("Feature Movies", f"{mov_cnt:,}", f"{mov_cnt/n_tot*100:.1f}% catalog share", "🎞️")
    with c3:
        render_kpi("TV Series", f"{tv_cnt:,}", f"{tv_cnt/n_tot*100:.1f}% catalog share", "📺")
    with c4:
        render_kpi("Countries", f"{n_cntry:,}", "Primary production hubs", "🌐")
    with c5:
        render_kpi("Median Release", f"{med_yr}", f"{filtered_df['Cluster'].nunique()} / 12 active clusters", "📅")

    col1, col2 = st.columns([1.0, 1.55])
    with col1:
        type_counts = filtered_df["type"].value_counts().reset_index()
        type_counts.columns = ["type", "count"]
        fig_donut = px.pie(
            type_counts, names="type", values="count", hole=0.58,
            color="type", color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#38BDF8"},
            title="Catalog Format Split",
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label", marker=dict(line=dict(color="#09090B", width=3)))
        st.plotly_chart(style_plotly(fig_donut, 390), width="stretch")

    with col2:
        yr_df = (
            filtered_df.dropna(subset=["year_added"])
            .assign(year_added=lambda d: d["year_added"].astype(int))
            .groupby(["year_added", "type"])
            .size()
            .reset_index(name="Titles")
        )
        fig_area = px.area(
            yr_df[yr_df["year_added"] >= 2012],
            x="year_added", y="Titles", color="type", markers=True,
            color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#38BDF8"},
            title="Catalog Expansion Timeline (Annual Additions by Format)",
        )
        st.plotly_chart(style_plotly(fig_area, 390), width="stretch")

    tab_g, tab_r, tab_cards = st.tabs(["🎭 Genre & Rating Breakdown", "⏱️ Runtime & Release Era", "🍿 Featured Catalog Shelf"])

    with tab_g:
        ca, cb = st.columns(2)
        with ca:
            genres_exp = filtered_df["listed_in"].str.split(", ").explode().value_counts().head(12).reset_index()
            genres_exp.columns = ["Genre", "Count"]
            fig_gen = px.bar(
                genres_exp.sort_values("Count"), x="Count", y="Genre", orientation="h",
                color="Count", color_continuous_scale=["#521318", "#E50914", "#FF6B73"],
                title="Top 12 Multi-Label Genres",
            )
            fig_gen.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_plotly(fig_gen, 420), width="stretch")
        with cb:
            tree_df = (
                filtered_df.groupby(["type", "rating_category"])
                .size()
                .reset_index(name="Count")
            )
            fig_sun = px.sunburst(
                tree_df, path=["type", "rating_category"], values="Count",
                color="type", color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#38BDF8"},
                title="Format → Audience Maturity Tier Hierarchy",
            )
            st.plotly_chart(style_plotly(fig_sun, 420), width="stretch")

    with tab_r:
        rc1, rc2 = st.columns(2)
        with rc1:
            mov_d = filtered_df["movie_duration_min"].dropna()
            fig_dur = px.histogram(
                mov_d, nbins=35, color_discrete_sequence=[NETFLIX_RED],
                title="Movie Runtime Distribution (Minutes)",
                labels={"value": "Duration (min)"},
            )
            fig_dur.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig_dur, 390), width="stretch")
        with rc2:
            tv_s = filtered_df["tv_seasons"].dropna().astype(int).value_counts().sort_index().head(10).reset_index()
            tv_s.columns = ["Seasons", "Count"]
            fig_tv = px.bar(
                tv_s, x="Seasons", y="Count", text="Count",
                color_discrete_sequence=["#38BDF8"],
                title="TV Series Season Count Distribution (Top 10)",
            )
            fig_tv.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_tv, 390), width="stretch")

    with tab_cards:
        st.caption("Showing a curated sample of titles matching your active sidebar filters.")
        shelf_df = filtered_df.sort_values("release_year", ascending=False).head(9)
        render_poster_cards(shelf_df, show_similarity=False)


# =============================================================================
# PAGE 2: GLOBAL & FORMAT SHIFT
# =============================================================================
elif page == "🌍 Global & Format Shift":
    hero_banner(
        "Geographic & Temporal Strategy",
        "GLOBAL CATALOGS & TV-VS-MOVIE PIVOT",
        "Investigate regional specialization across 79+ producing countries and quantify Netflix's multi-year strategic shift toward serialized TV programming.",
    )

    country_counts = (
        df[df["primary_country"] != "Unknown"]
        .groupby(["primary_country", "type"])
        .size()
        .unstack(fill_value=0)
    )
    country_counts["Total"] = country_counts.sum(axis=1)
    country_counts["TV_Share_%"] = (country_counts["TV Show"] / country_counts["Total"] * 100).round(1)
    country_counts = country_counts.sort_values("Total", ascending=False).reset_index()

    fig_map = px.choropleth(
        country_counts,
        locations="primary_country",
        locationmode="country names",
        color="Total",
        hover_name="primary_country",
        hover_data={"Movie": True, "TV Show": True, "TV_Share_%": True, "primary_country": False},
        color_continuous_scale=["#2B090C", "#99060D", "#E50914", "#FF6B73"],
        title="Global Netflix Production Footprint",
    )
    fig_map.update_geos(bgcolor="rgba(0,0,0,0)", lakecolor="#09090B", landcolor="#1E1E26", subunitcolor="#2A2A35", showframe=False)
    st.plotly_chart(style_plotly(fig_map, 470), width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        top12_c = country_counts.head(12).melt(
            id_vars=["primary_country", "Total", "TV_Share_%"],
            value_vars=["Movie", "TV Show"],
            var_name="Type", value_name="Titles",
        )
        fig_ct = px.bar(
            top12_c, y="primary_country", x="Titles", color="Type",
            orientation="h", barmode="stack",
            color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#38BDF8"},
            title="Top 12 Countries: Movies vs. TV Shows Volume",
        )
        fig_ct.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(style_plotly(fig_ct, 430), width="stretch")

    with c_right:
        yr_share = (
            df.dropna(subset=["year_added"])
            .assign(year_added=lambda d: d["year_added"].astype(int))
            .groupby(["year_added", "type"])
            .size()
            .unstack(fill_value=0)
        )
        yr_share["TV_Share_%"] = (yr_share["TV Show"] / (yr_share["Movie"] + yr_share["TV Show"]) * 100).round(1)
        yr_sub = yr_share.loc[yr_share.index >= 2013].reset_index()
        fig_tv_pct = px.bar(
            yr_sub, x="year_added", y="TV_Share_%", text="TV_Share_%",
            color="TV_Share_%", color_continuous_scale=["#0F4C5C", "#38BDF8", "#7DD3FC"],
            title="TV Series Share (%) of Annual Additions (2013 - 2021)",
        )
        fig_tv_pct.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_tv_pct.update_layout(coloraxis_showscale=False, yaxis_range=[0, 56])
        st.plotly_chart(style_plotly(fig_tv_pct, 430), width="stretch")

    st.markdown("### 🔍 Country Deep-Dive Spotlight")
    sel_c = st.selectbox("Select Country Profile", country_counts["primary_country"].head(30).tolist())
    c_df = df[df["primary_country"] == sel_c]

    m1, m2, m3, m4 = st.columns(4)
    rank_num = int(country_counts.index[country_counts["primary_country"] == sel_c][0] + 1)
    with m1:
        render_kpi("Total Titles", f"{len(c_df):,}", f"Global Rank #{rank_num}", "🏆")
    with m2:
        render_kpi("Movies / TV", f"{(c_df['type']=='Movie').mean()*100:.1f}% / {(c_df['type']=='TV Show').mean()*100:.1f}%", "Format split", "⚖️")
    with m3:
        render_kpi("Dominant Tier", c_df["rating_category"].mode()[0], f"Mode rating: {c_df['rating'].mode()[0]}", "🔞")
    with m4:
        render_kpi("Top Genre", c_df["primary_genre"].mode()[0], "Most tagged category", "🎭")

    render_poster_cards(c_df.sort_values("release_year", ascending=False).head(6), show_similarity=False)


# =============================================================================
# PAGE 3: CLUSTER STUDIO (12 AI SEGMENTS)
# =============================================================================
elif page == "🧠 Cluster Studio (12 AI Segments)":
    hero_banner(
        "Unsupervised ML • K-Means / Agglomerative / GMM",
        "12-CLUSTER CONTENT SEGMENTATION STUDIO",
        "Explore semantic clusters built from 4,000-D TF-IDF n-grams compressed via L2-normalized 25-D SVD. Compare model metrics and inspect tailored stakeholder strategies.",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Winning Model", "K-Means (k=12)", "k-means++ • n_init=20", "🥇")
    with k2:
        render_kpi("Silhouette Score", "0.3090", "+52.7% over baseline k=6", "📈")
    with k3:
        render_kpi("Calinski-Harabasz", "823.19", "Highest macro separation", "🎯")
    with k4:
        render_kpi("Explainability", "99.42%", "Surrogate RF fidelity • ARI 0.777", "🔬")

    tab_viz, tab_bench = st.tabs(["🌌 Interactive 2D Cluster Map", "⚖️ Model Benchmark Comparison"])
    profiles = bundle["cluster_profiles"].copy()
    profiles["Segment_Name"] = profiles["Cluster"].map(lambda c: SEGMENT_METADATA[c][0])

    with tab_viz:
        col_pca, col_bar = st.columns([1.45, 1.0])
        with col_pca:
            sample_viz = df.sample(n=min(3500, len(df)), random_state=42)
            fig_pca = px.scatter(
                sample_viz, x="PCA_1", y="PCA_2", color="Segment_Name",
                hover_data=["title", "type", "primary_country", "rating", "listed_in"],
                color_discrete_sequence=PALETTE_CINEMA,
                title="2D PCA Projection of 12 Netflix Segments (Sample n=3,500)",
                opacity=0.80,
            )
            fig_pca.update_traces(marker=dict(size=6))
            fig_pca.update_layout(legend=dict(font=dict(size=10), title="Segment"))
            st.plotly_chart(style_plotly(fig_pca, 490), width="stretch")

        with col_bar:
            fig_cl = px.bar(
                profiles.sort_values("Size"), x="Size", y="Segment_Name", orientation="h",
                color="TV_Show_%", color_continuous_scale=["#E50914", "#A855F7", "#38BDF8"],
                title="Segment Volumes Colored by TV Show Share (%)",
            )
            st.plotly_chart(style_plotly(fig_cl, 490), width="stretch")

    with tab_bench:
        model_bench = pd.DataFrame([
            {"Model": "K-Means (Tuned k=12)", "Silhouette": 0.3090, "Calinski_Harabasz": 823.19, "Davies_Bouldin": 1.7696, "Min_Size": 313, "Max_Size": 1006, "Role": "Production Best"},
            {"Model": "GMM (Tuned tied k=12)", "Silhouette": 0.3029, "Calinski_Harabasz": 729.47, "Davies_Bouldin": 1.5550, "Min_Size": 294, "Max_Size": 1513, "Role": "Soft-Probabilistic Runner-Up"},
            {"Model": "Agglomerative (Tuned ward k=12)", "Silhouette": 0.2824, "Calinski_Harabasz": 749.82, "Davies_Bouldin": 1.7398, "Min_Size": 285, "Max_Size": 1598, "Role": "Hierarchical Benchmark"},
        ])
        st.dataframe(model_bench, width="stretch", hide_index=True)

        fig_bench = px.bar(
            model_bench, x="Model", y="Silhouette", color="Model", text="Silhouette",
            color_discrete_sequence=[NETFLIX_RED, "#38BDF8", "#A855F7"],
            title="Silhouette Score Comparison Across Tuned Algorithms (k=12)",
        )
        fig_bench.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_bench.update_layout(showlegend=False, yaxis_range=[0, 0.38])
        st.plotly_chart(style_plotly(fig_bench, 360), width="stretch")

    st.markdown("### 🎬 Segment Deep-Dive & Stakeholder Playbook")
    seg_options = [f"Cluster {c} — {SEGMENT_METADATA[c][0]}" for c in sorted(SEGMENT_METADATA)]
    chosen_label = st.selectbox("Select Content Segment", seg_options)
    chosen_cl = int(chosen_label.split(" — ")[0].replace("Cluster ", ""))
    cl_prof = profiles[profiles["Cluster"] == chosen_cl].iloc[0]
    cl_df = df[df["Cluster"] == chosen_cl]
    seg_name, seg_strat, seg_color = SEGMENT_METADATA[chosen_cl]

    st.markdown(
        f"""
        <div class="glass-panel" style="border-left: 4px solid {seg_color};">
            <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:10px;">
                <span class="tag-red">CLUSTER {chosen_cl}</span>
                <span style="font-size:1.25rem; font-weight:800; color:#FFFFFF;">{html.escape(seg_name)}</span>
                <span class="tag-dark">{int(cl_prof['Size']):,} Titles ({cl_prof['Share_%']:.1f}%)</span>
                <span class="tag-dark">{cl_prof['TV_Show_%']:.1f}% TV Shows</span>
                <span class="tag-dark">Top Country: {html.escape(str(cl_prof['Top_Country']))}</span>
                <span class="tag-dark">Mode Rating: {html.escape(str(cl_prof['Mode_Rating']))}</span>
            </div>
            <p style="margin:6px 0; color:#D4D4D8;"><b>Top TF-IDF Signals:</b> <code>{html.escape(str(cl_prof['Top_TFIDF_Keywords']))}</code></p>
            <p style="margin:6px 0 0 0; color:#46D369;"><b>Recommended Strategy:</b> {html.escape(seg_strat)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    search_cl = st.text_input("Filter titles inside this segment (optional)", "")
    disp_cl = cl_df if not search_cl else cl_df[cl_df["title"].str.contains(search_cl, case=False, na=False)]
    render_poster_cards(disp_cl.head(9), show_similarity=False)


# =============================================================================
# PAGE 4: MORE LIKE THIS ENGINE
# =============================================================================
elif page == "🎯 More Like This Engine":
    hero_banner(
        "Cosine Similarity • 25-D SVD Space",
        "MORE LIKE THIS — SMART RECOMMENDER",
        "Pick any title from Netflix's 7,787-title library to surface its closest semantic matches styled like a live streaming recommendation shelf.",
    )

    c_seed, c_n, c_scope = st.columns([2.2, 1.0, 1.1])
    with c_seed:
        all_titles = sorted(df["title"].tolist())
        default_idx = all_titles.index("Stranger Things") if "Stranger Things" in all_titles else 0
        selected_title = st.selectbox("Select Seed Title", all_titles, index=default_idx)
    with c_n:
        top_n = st.slider("Recommendations", 3, 12, 6)
    with c_scope:
        scope = st.radio("Matching Mode", ["Same Cluster", "Full Catalog"], horizontal=True)

    seed_row = df[df["title"] == selected_title].iloc[0]
    seed_idx = seed_row.name
    seed_color = SEGMENT_METADATA[int(seed_row["Cluster"])][2]

    st.markdown(
        f"""
        <div class="glass-panel" style="border-left: 5px solid {seed_color}; background: linear-gradient(120deg, {seed_color}1A 0%, rgba(20,20,26,0.92) 70%);">
            <div style="font-size:0.75rem; font-weight:800; letter-spacing:0.12em; color:{seed_color}; text-transform:uppercase;">SELECTED SEED TITLE</div>
            <h2 style="margin:4px 0 8px 0; color:#FFFFFF;">{html.escape(str(seed_row['title']))}</h2>
            <div class="poster-meta" style="margin-bottom:10px;">
                <span class="tag-red">{html.escape(str(seed_row['type']))}</span>
                <span class="tag-dark">Cluster {int(seed_row['Cluster'])}: {html.escape(str(seed_row['Segment_Name']))}</span>
                <span class="tag-dark">{html.escape(str(seed_row['rating']))}</span>
                <span class="tag-dark">{int(seed_row['release_year'])}</span>
                <span class="tag-dark">{html.escape(str(seed_row['duration']))}</span>
                <span class="tag-dark">{html.escape(str(seed_row['primary_country']))}</span>
            </div>
            <div style="color:#E4E4E7; font-size:0.86rem; font-weight:600; margin-bottom:4px;">{html.escape(str(seed_row['listed_in']))}</div>
            <div style="color:#B4B4BE; font-size:0.90rem;">{html.escape(str(seed_row['description']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cand_idx = (
        df[df["Cluster"] == seed_row["Cluster"]].index.to_numpy()
        if scope == "Same Cluster"
        else df.index.to_numpy()
    )
    sims = cosine_similarity(X_svd[seed_idx].reshape(1, -1), X_svd[cand_idx]).ravel()
    order = np.argsort(sims)[::-1]

    rec_indices, rec_scores = [], []
    for pos in order:
        ri = cand_idx[pos]
        if ri != seed_idx:
            rec_indices.append(ri)
            rec_scores.append(float(sims[pos]))
        if len(rec_indices) >= top_n:
            break

    rec_cards_df = df.loc[rec_indices].copy()
    rec_cards_df["Similarity"] = rec_scores

    st.markdown(f"### 🍿 Top {len(rec_cards_df)} Recommended Titles")
    render_poster_cards(rec_cards_df, show_similarity=True)

    with st.expander("View Similarity Chart & Download CSV", expanded=False):
        fig_sim = px.bar(
            rec_cards_df.sort_values("Similarity"),
            x="Similarity", y="title", orientation="h",
            color="Similarity", color_continuous_scale=["#7F1D1D", "#E50914", "#46D369"],
            title="Cosine Similarity Score Comparison",
        )
        fig_sim.update_layout(coloraxis_showscale=False, xaxis_range=[0, 1.05])
        st.plotly_chart(style_plotly(fig_sim, max(280, top_n * 38)), width="stretch")
        export_cols = ["title", "type", "Segment_Name", "primary_country", "rating", "release_year", "listed_in", "Similarity"]
        st.download_button(
            "Download Recommendations CSV",
            data=rec_cards_df[export_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"recommendations_{selected_title.replace(' ', '_')}.csv",
            mime="text/csv",
        )


# =============================================================================
# PAGE 5: LIVE TITLE CLASSIFIER
# =============================================================================
elif page == "🔮 Live Title Classifier":
    hero_banner(
        "Real-Time Inference • Joblib Production Bundle",
        "LIVE UNSEEN TITLE CLASSIFIER",
        "Test new scripts or upcoming acquisitions in real time. The pipeline transforms your input through TF-IDF, 25-D SVD, and K-Means to predict segment fit and closest comps.",
    )

    preset = st.selectbox(
        "Load a Quick Demo Scenario",
        [
            "Custom Input",
            "K-Drama Cyber Thriller (TV Show)",
            "Stand-Up Comedy Special (Movie)",
            "Kids Animated Adventure (Movie)",
            "Space & Nature Documentary (Movie)",
        ],
    )
    presets = {
        "Custom Input": ("", "Movie", "Dramas, International Movies", "United States", "Adults (17+)", "", "", ""),
        "K-Drama Cyber Thriller (TV Show)": (
            "Shadow Protocol", "TV Show", "Crime TV Shows, International TV Shows, TV Thrillers",
            "South Korea", "Adults (17+)", "Bong Joon-ho", "Lee Jung-jae, Park Hae-soo",
            "An undercover detective in Seoul uncovers a dark cyber syndicate infiltrating government agencies.",
        ),
        "Stand-Up Comedy Special (Movie)": (
            "Laughter Unfiltered", "Movie", "Stand-Up Comedy",
            "United States", "Adults (17+)", "Marcus Raboy", "Hasan Minhaj",
            "A sharp comedian delivers hilarious stand-up observations on modern family life, travel, and technology.",
        ),
        "Kids Animated Adventure (Movie)": (
            "Starlight Paws", "Movie", "Children & Family Movies, Comedies",
            "Canada", "Kids & Family", "", "",
            "A curious golden retriever and a playful robot fox journey across magical islands to rescue their family.",
        ),
        "Space & Nature Documentary (Movie)": (
            "Planets Beyond", "Movie", "Documentaries, Science & Nature Docs",
            "United Kingdom", "Kids & Family", "", "",
            "Astronomers and oceanographers explore distant exoplanets and extreme habitats on Earth.",
        ),
    }
    p_title, p_type, p_genres, p_country, p_tier, p_dir, p_cast, p_desc = presets[preset]

    with st.form("predict_form"):
        f1, f2 = st.columns(2)
        with f1:
            in_title = st.text_input("Title Name", value=p_title or "Untitled Netflix Original")
            in_type = st.selectbox("Content Format", ["Movie", "TV Show"], index=0 if p_type == "Movie" else 1)
            in_genres = st.text_input("Genre Tags (comma-separated)", value=p_genres)
            in_country = st.text_input("Primary Country", value=p_country)
        with f2:
            tier_opts = ["Adults (17+)", "Teens (13-16)", "Kids & Family", "Unrated / Other"]
            in_tier = st.selectbox("Audience Maturity Tier", tier_opts, index=tier_opts.index(p_tier))
            in_dir = st.text_input("Director(s) (optional)", value=p_dir)
            in_cast = st.text_input("Featured Cast (optional)", value=p_cast)
        in_desc = st.text_area("Plot Synopsis", value=p_desc, height=105)
        submitted = st.form_submit_button("Predict Content Segment")

    if submitted:
        raw_corpus = " ".join(p for p in [in_genres, in_genres, in_desc, in_type, in_tier, in_country, in_dir, in_cast] if p)
        cleaned = preprocess_text(raw_corpus)
        if not cleaned:
            st.error("Please enter genres or a plot synopsis so the NLP vectorizer can extract features.")
        else:
            vec_tfidf = bundle["tfidf_vectorizer"].transform([cleaned])
            vec_svd = bundle["normalizer"].transform(bundle["svd_model"].transform(vec_tfidf))
            pred_cl = int(bundle["kmeans_model"].predict(vec_svd)[0])

            seg_name, seg_strategy, seg_color = SEGMENT_METADATA[pred_cl]
            prof = bundle["cluster_profiles"].set_index("Cluster").loc[pred_cl]

            c1, c2, c3 = st.columns(3)
            with c1:
                render_kpi("Assigned Segment", f"Cluster {pred_cl}", seg_name, "🧠")
            with c2:
                render_kpi("Segment Footprint", f"{int(prof['Size']):,} titles", f"{prof['Share_%']:.1f}% of catalog", "📊")
            with c3:
                render_kpi("Segment Format Mix", f"{prof['TV_Show_%']:.1f}% TV", f"Top Hub: {prof['Top_Country']}", "🌍")

            st.markdown(
                f"""
                <div class="glass-panel" style="border-left: 4px solid {seg_color};">
                    <h3 style="margin:0 0 8px 0; color:#FFFFFF;">'{html.escape(in_title)}' → Cluster {pred_cl}: {html.escape(seg_name)}</h3>
                    <p style="margin:4px 0; color:#D4D4D8;"><b>Extracted NLP Tokens:</b> <code>{html.escape(cleaned)}</code></p>
                    <p style="margin:4px 0; color:#D4D4D8;"><b>Cluster Signature Keywords:</b> <code>{html.escape(str(prof['Top_TFIDF_Keywords']))}</code></p>
                    <p style="margin:8px 0 0 0; color:#46D369;"><b>Go-To-Market Strategy:</b> {html.escape(seg_strategy)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            cl_idx = df[df["Cluster"] == pred_cl].index.to_numpy()
            sims = cosine_similarity(vec_svd, X_svd[cl_idx]).ravel()
            top6 = np.argsort(sims)[::-1][:6]
            nearest_df = df.iloc[cl_idx[top6]].copy()
            nearest_df["Similarity"] = sims[top6]

            st.markdown("### 🎯 Closest Existing Netflix Comps in This Segment")
            render_poster_cards(nearest_df, show_similarity=True)
