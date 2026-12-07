<div align="center">

<!-- Animated Custom Hero Banner -->
<img src="assets/netflix-hero.svg" alt="Netflix Content Intelligence Studio Banner" width="100%"/>

<br/><br/>

<!-- Animated Typing Tagline -->
<a href="https://github.com/Akshay-Notfound/NETFLIX-CONTENT-INTELLIGENCE-STUDIO">
  <img src="https://readme-typing-svg.demolab.com?font=Plus+Jakarta+Sans&weight=700&size=20&duration=3000&pause=900&color=E50914&center=true&vCenter=true&multiline=false&width=760&lines=7%2C787+Netflix+Titles+Clustered+into+12+AI+Segments;TF-IDF+%2B+25D+SVD+%2B+K-Means+%7C+Silhouette+0.3090+%7C+99.42%25+Fidelity;Interactive+Streamlit+Studio+Dashboard+%26+Real-Time+Recommender" alt="Typing SVG" />
</a>

<br/>

<!-- Action & Repo Status Badges -->
<p>
  <a href="https://share.streamlit.io/">
    <img src="https://img.shields.io/badge/Deploy%20on-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Deploy to Streamlit Cloud"/>
  </a>
  <a href="Netflix_Movies_and_TV_Shows_Clustering.ipynb">
    <img src="https://img.shields.io/badge/Notebook-Jupyter%20Capstone-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebook"/>
  </a>
  <img src="https://img.shields.io/github/repo-size/Akshay-Notfound/NETFLIX-CONTENT-INTELLIGENCE-STUDIO?style=for-the-badge&color=E50914&logo=github" alt="Repo Size"/>
  <img src="https://img.shields.io/github/last-commit/Akshay-Notfound/NETFLIX-CONTENT-INTELLIGENCE-STUDIO?style=for-the-badge&color=18181C&logo=git&logoColor=F05032" alt="Last Commit"/>
</p>

<!-- Tech Stack Logos & Badges -->
<p>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-UI%20Studio-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-KMeans%20%7C%20GMM%20%7C%20Ward-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"/>
  <img src="https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly"/>
  <img src="https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/NumPy-Vector%20Ops-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/SciPy-Hypothesis%20Tests-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy"/>
</p>

<p>
  <img src="https://skillicons.dev/icons?i=python,sklearn,py,git,github,vscode&theme=dark" alt="Tech Stack Icons"/>
</p>

</div>

---

## 📑 Table of Contents
- [🎯 Business Problem & Objectives](#-business-problem--objectives)
- [⚙️ End-to-End ML Architecture](#️-end-to-end-ml-architecture)
- [📊 Exploratory Insights & Hypothesis Testing](#-exploratory-insights--hypothesis-testing)
- [🤖 Clustering Model Benchmarks](#-clustering-model-benchmarks)
- [🧠 12 Discovered Content Segments](#-12-discovered-content-segments)
- [🖥️ Streamlit Studio Dashboard](#️-streamlit-studio-dashboard)
- [🚀 Deploy on Streamlit Cloud & Run Locally](#-deploy-on-streamlit-cloud--run-locally)
- [📁 Repository Structure](#-repository-structure)

---

## 🎯 Business Problem & Objectives

This project analyzes **7,787 Netflix titles** (`5,377 Movies` and `2,410 TV Shows`) collected from Flixable across **12 metadata attributes** (`show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, and `description`).

| Core Objective | Key Analytical Question | Outcome |
|---|---|---|
| **1. Exploratory Data Analysis** | How are formats, ratings, runtimes, genres, and cast distributed? | **15 UBM Visualizations** + exceptional-case audit |
| **2. Geographic Content Mix** | What type of content is available across different countries? | Regional specialization quantified across **79+ countries** |
| **3. Format Shift Detection** | Is Netflix shifting focus from Movies to TV Shows over recent years? | TV share climbed from **25.5% (2018)** to **34.7% (2020)** |
| **4. Unsupervised NLP Clustering** | Can similar titles be grouped via plot & metadata text features? | **12 balanced AI clusters** + live **More Like This** recommender |

---

## ⚙️ End-to-End ML Architecture

<div align="center">
  <img src="assets/ml-pipeline.svg" alt="Animated ML Pipeline Architecture" width="100%"/>
</div>

<details>
<summary><b>🔍 Click to expand Mermaid Architecture & 10-Step NLP Pipeline Details</b></summary>

```mermaid
flowchart LR
    A["Raw CSV<br/>7,787 Titles"] --> B["Data Wrangling<br/>Dates, Durations, Ratings"]
    B --> C["10-Step NLP Cleaning<br/>Contractions, Stopwords, Lemma"]
    C --> D["TF-IDF Vectorizer<br/>4,000 Features (1-2 n-grams)"]
    D --> E["TruncatedSVD (25D)<br/>+ L2 Cosine Normalization"]
    E --> F["Tuned K-Means (k=12)<br/>Silhouette: 0.3090"]
    F --> G["Streamlit Studio UI<br/>Explorer + Recommender + Classifier"]
```

</details>

---

## 📊 Exploratory Insights & Hypothesis Testing

### Key Catalog Findings
- **Catalog Split**: **69.05% Movies** (`5,377`, median runtime `98 min`) vs. **30.95% TV Shows** (`2,410`, where `66.7%` have `1 Season`).
- **Regional Format Polarization**: **India** is `92.4%` Movies, the **US** is `72.8%` Movies / `27.2%` TV Shows, the **UK** is `59.1%` Movies / `40.9%` TV Shows, while **Japan (`68.4%`)** and **South Korea (`78.4%`)** are heavily TV-series driven.
- **Exceptional Cases Uncovered**: `92.4%` of TV Shows lack a single listed `director` (vs. `3.0%` for Movies); `18` plot descriptions repeat across `34` rows (regional dubs); movie runtimes span from `3 min` (*Silent*) to `312 min` (*Black Mirror: Bandersnatch*).

### Statistical Hypothesis Testing ($\alpha = 0.05$)

| Hypothesis Tested | Statistical Test(s) | Test Statistic | P-Value | Verdict |
|---|---|---|---|---|
| **H1**: Producing country vs. maturity rating tier | Pearson Chi-Square ($\chi^2$) | $\chi^2 = 392.3462$ ($\text{dof}=12$) | `1.58e-76` | **Reject $H_0$** (Strong association) |
| **H2**: TV Shows vs. Movies release recency | Welch's $t$-test & Mann-Whitney $U$ | $t = 18.6779$ | `2.23e-76` | **Reject $H_0$** (TV is newer: `2016.2` vs `2012.9`) |
| **H3**: Movie duration across top 4 genres | One-Way ANOVA & Kruskal-Wallis | $F = 304.2748$ | `1.31e-177` | **Reject $H_0$** (Genre drives runtime) |

---

## 🤖 Clustering Model Benchmarks

All three unsupervised algorithms were trained on L2-normalized **25-D `TruncatedSVD`** embeddings and tuned via systematic hyperparameter sweeps (`k=12` selected):

| Clustering Algorithm | Configuration | Silhouette Score ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | Min / Max Cluster |
|---|---|---:|---:|---:|---:|
| **K-Means (Tuned)** 🏆 | `k=12`, `k-means++`, `n_init=20` | **`0.3090`** | **`823.19`** | `1.7696` | `313 / 1,006` |
| **Gaussian Mixture (Tuned)** | `k=12`, `covariance_type="tied"` | `0.3029` | `729.47` | **`1.5550`** | `294 / 1,513` |
| **Agglomerative (Tuned)** | `k=12`, `linkage="ward"` | `0.2824` | `749.82` | `1.7398` | `285 / 1,598` |

> **Validation Highlights**: Out-of-sample holdout stability (80/20 split) achieved **Adjusted Rand Index `0.7773`**, and a surrogate Random Forest classifier explained cluster assignments with **`99.42%` fidelity**.

---

## 🧠 12 Discovered Content Segments

| Cluster | Segment Name | Size (Share) | TV Share | Top Hub & Mode Rating | Stakeholder Strategy |
|:---:|---|---:|---:|---|---|
| **0** | International Rom-Coms & Dramas | 662 (8.5%) | 34.4% | India • `TV-14` | Festive cross-promotion & localized subtitles |
| **1** | Independent & International Dramas | 556 (7.1%) | 0.0% | USA • `TV-MA` | "Critically Acclaimed Indie Cinema" shelves |
| **2** | Global & Teen/Adult Social Dramas | 548 (7.0%) | 27.0% | India • `TV-MA` | Young-adult regional social drama focus |
| **3** | Documentaries & Investigative Series | 1,006 (12.9%) | 34.5% | USA • `TV-MA` | Non-fiction anchor & investigative series |
| **4** | Action & Adventure Blockbusters | 850 (10.9%) | 17.5% | USA • `TV-MA` | High-octane weekend action & franchise push |
| **5** | Horror, Mystery & Sci-Fi Thrillers | 710 (9.1%) | 11.8% | USA • `TV-MA` | Halloween tentpoles & sci-fi fan retention |
| **6** | Stand-Up Comedy & Talk Specials | 379 (4.9%) | 13.7% | USA • `TV-MA` | High-margin 60-min quick-watch specials |
| **7** | Music, Musicals & Concert Films | 313 (4.0%) | 0.3% | USA • `TV-14` | Tie-ins with live tours & soundtrack drops |
| **8** | Kids' TV & Animated Series | 524 (6.7%) | 84.9% | USA • `TV-Y` | Multi-season Kids Profile retention |
| **9** | Children & Family Feature Films | 502 (6.4%) | 0.0% | USA • `PG` | Weekend "Family Movie Night" collections |
| **10** | Crime TV, Reality & Global Series | 942 (12.1%) | 80.5% | USA • `TV-MA` | Binge-retention & K-Drama localization |
| **11** | Mainstream & Global Comedy-Dramas | 795 (10.2%) | 24.9% | USA • `TV-MA` | Broad-appeal cross-household carousel |

---

## 🖥️ Streamlit Studio Dashboard

The interactive frontend in [`app.py`](app.py) features a dark Netflix Studio glassmorphism UI with **5 specialized workspaces**:

1. **📊 Executive Showcase** — Dynamic sidebar filters, 5 glassmorphic KPI cards, format donut, expansion timeline, format-to-rating sunburst, and a **Featured Catalog Shelf**.
2. **🌍 Global & Format Shift** — Interactive world choropleth map, top-12 country format breakdown, annual TV share (%) trajectory, and Country Deep-Dive Spotlight.
3. **🧠 Cluster Studio (12 AI Segments)** — Interactive 3,500-title 2D PCA cluster scatter map, model benchmark comparison, and segment playbook cards.
4. **🎯 More Like This Engine** — Pick any of the 7,787 titles to generate Top-$N$ cosine-similarity recommendations with green `% Semantic Match` poster cards and CSV export.
5. **🔮 Live Title Classifier** — Enter metadata for any unseen concept/acquisition (or load demo presets) to predict its cluster and surface the closest existing comps in real time.

---

## 🚀 Deploy on Streamlit Cloud & Run Locally

### 1️⃣ Deploy on Streamlit Community Cloud (1 Minute)
1. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with GitHub.
2. Click **"New app"** and select repository **`Akshay-Notfound/NETFLIX-CONTENT-INTELLIGENCE-STUDIO`**.
3. Set **Branch** to `main` and **Main file path** to `app.py`.
4. Click **"Deploy!"** — Streamlit Cloud automatically installs [`requirements.txt`](requirements.txt) and applies [`.streamlit/config.toml`](.streamlit/config.toml).

### 2️⃣ Run Locally
```bash
git clone https://github.com/Akshay-Notfound/NETFLIX-CONTENT-INTELLIGENCE-STUDIO.git
cd NETFLIX-CONTENT-INTELLIGENCE-STUDIO
pip install -r requirements.txt
python -m streamlit run app.py
```

---

## 📁 Repository Structure

```text
NETFLIX-CONTENT-INTELLIGENCE-STUDIO/
├── .streamlit/
│   └── config.toml                              # Netflix dark theme & server settings
├── assets/
│   ├── netflix-hero.svg                         # Animated SVG hero banner
│   └── ml-pipeline.svg                          # Animated 5-stage ML architecture SVG
├── app.py                                       # Ultra-realistic Streamlit Studio dashboard
├── Netflix_Movies_and_TV_Shows_Clustering.ipynb # Complete executed ML Capstone notebook
├── NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv   # Source dataset (7,787 rows x 12 columns)
├── netflix_clustering_pipeline.joblib           # Serialized TF-IDF + SVD + K-Means bundle
├── requirements.txt                             # Streamlit Community Cloud dependencies
├── .gitignore                                   # Clean repository exclusions
└── README.md                                    # Project documentation
```

---

<div align="center">

<!-- Animated Wave Footer -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:B20710,50:E50914,100:09090B&height=110&section=footer" width="100%"/>

**Built with ❤️ for Data Science & Machine Learning • [Akshay-Notfound](https://github.com/Akshay-Notfound)**

</div>
