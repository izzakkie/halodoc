import streamlit as st
import pandas as pd
import numpy as np
import os
import importlib.util
import joblib
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.multiclass import unique_labels
# --- top of app.py (sesuaikan) ---
import streamlit as st
from ui_style import apply_styles

apply_styles()

st.set_page_config(
    page_title="PAC vs CNB — Sentimen Halodoc",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- NAVBAR: gunakan ini satu-satunya definisi dan render sekali ---
NAVBAR_HTML = """
<div class="custom-navbar" role="banner" aria-label="Aplikasi Header">
  <div class="title" title="Analisis Sentimen Ulasan Aplikasi Halodoc di Google Play Store Menggunakan Passive-Aggressive Classifier dan Complement Naive Bayes">
    <div class="headline">
      Analisis Sentimen Ulasan Aplikasi Halodoc di Google Play Store Menggunakan Passive-Aggressive Classifier dan Complement Naive Bayes
    </div>
    <div class="sub">Project Mini • Sentimen Ulasan Halodoc</div>
  </div>

  <div class="meta">
    <div style="display:flex;align-items:center;gap:8px;">
      <span style="font-weight:600">PAC vs ComplementNB</span>
    </div>
    <div style="opacity:0.78;">edited by izzaaa</div>
  </div>
</div>
"""


# render sekali — pastikan ini dijalankan setelah st.set_page_config(...)
st.markdown(NAVBAR_HTML, unsafe_allow_html=True)


# ---- Helper functions & caching ----
@st.cache_resource
def try_load_joblib(path):
    try:
        return joblib.load(path)
    except Exception:
        raise

@st.cache_resource
def try_load_pickle(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        raise

@st.cache_resource
def load_model_any(path):
    """
    Try to load a model using joblib then pickle.
    Returns loaded object or raises Exception.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # Try joblib first
    try:
        return try_load_joblib(path)
    except Exception:
        try:
            return try_load_pickle(path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {path}: {e}")

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

# reuse detection & visualization helpers from original app
def detect_text_and_label_columns(df):
    text_candidates = ['review', 'text', 'ulasan', 'content', 'clean_review', 'review_clean',
                       'clean_text', 'body', 'comment', 'komentar']
    label_candidates = ['label', 'sentiment', 'kelas', 'target', 'sentimen', 'rating_label']

    cols_lower = {c.lower(): c for c in df.columns}
    text_col = next((cols_lower[cand] for cand in text_candidates if cand in cols_lower), None)
    label_col = next((cols_lower[cand] for cand in label_candidates if cand in cols_lower), None)

    if text_col is None:
        possible_texts = [c for c in df.columns if df[c].dtype == object]
        if possible_texts:
            avg_lens = {}
            for c in possible_texts:
                try:
                    avg_lens[c] = df[c].dropna().astype(str).map(len).mean()
                except Exception:
                    avg_lens[c] = 0
            if avg_lens:
                text_col = max(avg_lens, key=avg_lens.get)

    return text_col, label_col


def detect_rating_column(df):
    rating_candidates = ['rating', 'stars', 'star', 'score', 'bintang']
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in rating_candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    for c in df.select_dtypes(include=[np.number]).columns:
        try:
            vals = df[c].dropna()
            if len(vals) == 0:
                continue
            vmin, vmax = vals.min(), vals.max()
            if float(vmin) >= 1 and float(vmax) <= 5 and len(vals.unique()) <= 10:
                return c
        except Exception:
            continue
    for c in df.select_dtypes(include=['object']).columns:
        conv = pd.to_numeric(df[c], errors='coerce').dropna()
        if len(conv) == 0:
            continue
        if conv.min() >= 1 and conv.max() <= 5 and len(conv.unique()) <= 10:
            return c
    return None


from dateutil.parser import parse

def detect_date_column(df):
    date_candidates = ['date', 'tanggal', 'created_at', 'timestamp', 'time']
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in date_candidates:
        if cand in cols_lower:
            return cols_lower[cand]

    for c in df.select_dtypes(include=['object']).columns:
        sample = df[c].dropna().astype(str).head(200).values
        if len(sample) == 0:
            continue
        # quick heuristic: presence of separators / year hints
        if not any(('/' in s or '-' in s or '202' in s or '19' in s) for s in sample):
            continue

        # try parse each sample element with dateutil, count successes
        success = 0
        for s in sample:
            try:
                parse(s, fuzzy=False)
                success += 1
            except Exception:
                continue

        # consider it a date column if a reasonable fraction parsed
        if success >= max(3, int(0.05 * len(sample))):
            return c
    return None



def quick_wordcloud(text_series, title="Wordcloud (raw)", max_words=150):
    try:
        from wordcloud import WordCloud, STOPWORDS
    except Exception:
        st.info("Untuk menampilkan wordcloud, pasang library `wordcloud` (pip install wordcloud).")
        return
    text = " ".join(text_series.dropna().astype(str).values)
    if not text.strip():
        st.write("Tidak ada teks untuk wordcloud.")
        return
    wc = WordCloud(width=800, height=400, background_color='white', stopwords=set()).generate(text)
    fig, ax = plt.subplots(figsize=(2.3, 2))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def top_n_words(series, n=20):
    from collections import Counter
    import re
    text = " ".join(series.dropna().astype(str).values).lower()
    words = re.findall(r'\b\w+\b', text)
    stop = set(["dan","yang","di","ke","dari","untuk","ini","itu","adalah","yg","dengan","pada","saya","kami"])
    words = [w for w in words if w not in stop and len(w) > 1]
    from collections import Counter
    cnt = Counter(words)
    return pd.DataFrame(cnt.most_common(n), columns=['word','count'])

def plot_confusion(cm, labels=None):
    fig, ax = plt.subplots(figsize=(3, 2.5))
    sns = __import__('seaborn')

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 9}
    )

    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)
    ax.tick_params(axis='both', labelsize=8)

    fig.tight_layout()  # ⬅️ penting biar padding pas

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

# Snippet: Toggle & apply rating->label mapping (3-way) for Streamlit app
# Place this in your app.py (e.g. inside the Data or Overview tab) and ensure helper
# functions detect_rating_column and detect_text_and_label_columns are available.

import streamlit as st
import pandas as pd
import os


def apply_rating_to_label_mapping(df, rating_col, mapping='3way', new_label_col='label'):
    """
    Apply rating->label mapping to DataFrame and return new DataFrame copy with column new_label_col.
    mapping: '3way' or '5way' or a custom dict mapping ratings->labels
    """
    df = df.copy()
    if isinstance(mapping, str):
        if mapping == '3way':
            # 1-2 -> negative (0), 3 -> neutral (1), 4-5 -> positive (2)
            def map_fn(x):
                try:
                    v = float(x)
                except Exception:
                    return None
                if v <= 2:
                    return 'negative'
                if v == 3:
                    return 'neutral'
                if v >= 4:
                    return 'positive'
                return None
        elif mapping == '5way':
            def map_fn(x):
                try:
                    v = int(float(x))
                except Exception:
                    return None
                return str(v)
        else:
            raise ValueError('Unknown mapping string')
    elif isinstance(mapping, dict):
        def map_fn(x):
            return mapping.get(x, mapping.get(str(x), None))
    else:
        raise ValueError('mapping must be str or dict')

    df[new_label_col] = df[rating_col].apply(map_fn)
    return df


# -- Streamlit UI snippet --
# Put this inside your Data tab after you show dataset info. It will allow the user
# to select a dataset (raw/clean) that contains a rating column and map it to labels.

def render_rating_to_label_ui(raw_df=None, clean_df=None, data_dir='data'):
    st.subheader('Create labeled dataset from rating (manual mapping)')
    sel_src = st.selectbox('Sumber data untuk mapping:', ['raw', 'clean'], index=0)
    src_df = raw_df if sel_src == 'raw' else clean_df

    if src_df is None:
        st.info('Dataset sumber tidak tersedia. Pastikan raw/clean CSV tersedia.')
        return None

    rating_col = detect_rating_column(src_df)
    if rating_col is None:
        st.warning('Tidak menemukan kolom rating (1-5) secara otomatis di dataset terpilih.')
        # allow user to choose column manually
        possible = list(src_df.columns)
        manual = st.selectbox('Pilih kolom yang berisi rating (manual):', ['-- pilih --'] + possible)
        if manual == '-- pilih --':
            st.stop()
        rating_col = manual
    else:
        st.write(f'Deteksi kolom rating: **{rating_col}**')

    st.markdown('Mapping options:')
    map_choice = st.radio('Pilih mapping:', ['3way (1-2 neg, 3 neutral, 4-5 pos)', '5way (keep 1..5)', 'Custom dict'])
    custom_map = None
    if map_choice.startswith('3way'):
        mapping = '3way'
    elif map_choice.startswith('5way'):
        mapping = '5way'
    else:
        mapping = None
        st.write('Masukkan mapping custom dalam format JSON, contoh: {"1":"negative","2":"negative","3":"neutral","4":"positive","5":"positive"}')
        txt = st.text_area('Custom mapping (JSON)', height=120)
        if txt.strip():
            try:
                import json
                custom_map = json.loads(txt)
                mapping = custom_map
            except Exception as e:
                st.error(f'Gagal parse JSON: {e}')
                st.stop()

    save_to_file = st.checkbox('Simpan hasil labeled CSV ke folder data/', value=True)
    out_fname = st.text_input('Nama file output (CSV)', value='halodoclabelled_from_rating.csv')

    if st.button('Buat labeled dataset dari rating'):
        try:
            result_df = apply_rating_to_label_mapping(src_df, rating_col, mapping=mapping, new_label_col='label')
            # drop rows where label is None
            before = len(result_df)
            result_df = result_df[result_df['label'].notna()].reset_index(drop=True)
            after = len(result_df)
            st.success(f'Labeled dataset dibuat — rows kept: {after}/{before}')
            st.dataframe(result_df.head(200))

            csv_bytes = result_df.to_csv(index=False).encode('utf-8')
            st.download_button('Download labeled CSV', csv_bytes, file_name=out_fname)

            if save_to_file:
                out_path = os.path.join(data_dir, out_fname)
                try:
                    # ensure dir exists
                    os.makedirs(data_dir, exist_ok=True)
                    result_df.to_csv(out_path, index=False)
                    st.success(f'Saved labeled CSV to: {out_path}')
                except Exception as e:
                    st.error(f'Gagal menyimpan file: {e}')

            return result_df
        except Exception as e:
            st.error(f'Error saat membuat labeled dataset: {e}')
            return None

    return None


# ---- Paths (new structure, FIXED) ----
BASE_DIR = os.getcwd()

# folder struktur baru (sesuai screenshot)
DATA_DIR = os.path.join(BASE_DIR, 'assets', 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'assets', 'models')
NOTEBOOKS_DIR = os.path.join(BASE_DIR, 'assets', 'notebooks')

# dataset candidates
RAW_PATHS = [
    os.path.join(DATA_DIR, 'halodocreview.csv'),
    os.path.join(DATA_DIR, 'halodoc_review.csv'),
    os.path.join(DATA_DIR, 'halodoc_reveiw.csv'),
    os.path.join(DATA_DIR, 'halodoc_reviews.csv'),
]

CLEAN_PATHS = [
    os.path.join(DATA_DIR, 'halodocclean.csv'),
    os.path.join(DATA_DIR, 'halodoc_review_clean.csv'),
    os.path.join(DATA_DIR, 'halodoc_reveiw_clean.csv'),
]

LABELED_PATHS = [
    os.path.join(DATA_DIR, 'halodoclabelled.csv'),
    os.path.join(DATA_DIR, 'halodoc_labelled_full.csv'),
    os.path.join(DATA_DIR, 'halodoc_labeled_full.csv'),
    os.path.join(DATA_DIR, 'halodoc_labeled.csv'),
]

# model candidates — DISINI kita masukkan nama baru (best pipeline)
PAC_PATH_CANDIDATES = [
    os.path.join(MODELS_DIR, 'pac_pipeline_best.joblib'),
    os.path.join(MODELS_DIR, 'pac_pipeline.joblib'),
    os.path.join(MODELS_DIR, 'pac.pkl'),
    os.path.join(MODELS_DIR, 'PAC.pkl'),
]

CNB_PATH_CANDIDATES = [
    os.path.join(MODELS_DIR, 'cnb_pipeline_best.joblib'),
    os.path.join(MODELS_DIR, 'cnb_pipeline.joblib'),
    os.path.join(MODELS_DIR, 'cnb.pkl'),
    os.path.join(MODELS_DIR, 'CNB.pkl'),
]

# vectorizer — OPTIONAL (tidak dipakai jika pipeline sudah include TF-IDF)
TFIDF_PATH_CANDIDATES = [
    os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'),
    os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'),
]

# finder function
def find_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None

# resolved paths
RAW_PATH = find_existing(RAW_PATHS)
CLEAN_PATH = find_existing(CLEAN_PATHS)
LABELED_PATH = find_existing(LABELED_PATHS)

PAC_PATH = find_existing(PAC_PATH_CANDIDATES)
CNB_PATH = find_existing(CNB_PATH_CANDIDATES)
TFIDF_PATH = find_existing(TFIDF_PATH_CANDIDATES)


# ==========================================================
# =====================   SIDEBAR   =========================
# ==========================================================
# ---- Akses: pengguna vs peneliti ----
st.sidebar.subheader("Akses")

access_role = st.sidebar.radio(
    "Pilih akses:",
    ["pengguna", "peneliti"],
    index=0,
    help="Pilih 'peneliti' untuk UI lengkap (preprocessing, eval, predict). "
         "Pilih 'pengguna' untuk dokumentasi & ringkasan hasil."
)
st.sidebar.markdown("---")


paths = {
    'raw': RAW_PATH or 'missing',
    'clean': CLEAN_PATH or 'missing',
    'labeled': LABELED_PATH or 'missing',
    'tfidf': TFIDF_PATH or 'missing',
    'pac': PAC_PATH or 'missing',
    'cnb': CNB_PATH or 'missing'
}

loaded = {}
for k, p in paths.items():
    if p != 'missing' and os.path.exists(p):
        st.sidebar.success(f"Found: {os.path.basename(p)}")
        loaded[k] = True
    else:
        st.sidebar.warning(f"Missing: {k} ({p if p!='missing' else 'not provided'})")
        loaded[k] = False

# Try load TF-IDF (if present separately)
vectorizer = None
if loaded.get('tfidf') and TFIDF_PATH:
    try:
        vectorizer = load_model_any(TFIDF_PATH)
    except Exception as e:
        st.sidebar.error(f"Cannot load vectorizer: {e}")
        vectorizer = None

# Load PAC & CNB models (if present). They may be Pipelines (tfidf + clf) or raw classifiers.
pac_model = None
cnb_model = None
pac_is_pipeline = False
cnb_is_pipeline = False

if loaded.get('pac') and PAC_PATH:
    try:
        pac_model = load_model_any(PAC_PATH)
        # detect if pipeline (sklearn.pipeline.Pipeline)
        if hasattr(pac_model, 'named_steps') and 'tfidf' in getattr(pac_model, 'named_steps'):
            pac_is_pipeline = True
    except Exception as e:
        st.sidebar.error(f"Cannot load PAC model: {e}")
        pac_model = None

if loaded.get('cnb') and CNB_PATH:
    try:
        cnb_model = load_model_any(CNB_PATH)
        if hasattr(cnb_model, 'named_steps') and 'tfidf' in getattr(cnb_model, 'named_steps'):
            cnb_is_pipeline = True
    except Exception as e:
        st.sidebar.error(f"Cannot load CNB model: {e}")
        cnb_model = None

# Load CSV datasets (if exist)
raw_df = None
clean_df = None
labeled_df = None
if RAW_PATH:
    try:
        raw_df = load_csv(RAW_PATH)
    except Exception as e:
        st.sidebar.error(f"Cannot load raw CSV: {e}")

if CLEAN_PATH:
    try:
        clean_df = load_csv(CLEAN_PATH)
    except Exception as e:
        st.sidebar.error(f"Cannot load clean CSV: {e}")

if LABELED_PATH:
    try:
        labeled_df = load_csv(LABELED_PATH)
    except Exception as e:
        st.sidebar.error(f"Cannot load labeled CSV: {e}")


# ---- Rendering functions moved from Overview (kept identical) ----
def render_raw_overview(raw_df):
    mv = raw_df.isna().sum()
    mv = mv[mv > 0].sort_values(ascending=False)
    if len(mv):
        st.write("Missing values (per kolom):")
        st.dataframe(mv.reset_index().rename(columns={'index':'kolom',0:'missing_count'}))
    else:
        st.write("Tidak ada missing values terdeteksi.")

    text_col_raw, _ = detect_text_and_label_columns(raw_df)
    if text_col_raw:
        dup_cnt = raw_df.duplicated(subset=[text_col_raw]).sum()
        st.write(f"Duplikasi berdasarkan kolom teks `{text_col_raw}`:", int(dup_cnt))
    else:
        st.write("Kolom teks tidak terdeteksi otomatis di raw dataset.")

    date_col = detect_date_column(raw_df)
    if date_col:
        try:
            dates = pd.to_datetime(raw_df[date_col], errors='coerce')
            st.write(f"Rentang tanggal review berdasarkan `{date_col}`:")
            st.write(f"Min: {dates.min()}  —  Max: {dates.max()}")
            df_dates = dates.dropna().dt.to_period('M').value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(8,3))
            df_dates.plot(ax=ax)
            ax.set_title("Jumlah review per bulan (raw)")
            ax.set_xlabel("Bulan")
            ax.set_ylabel("Jumlah")
            st.pyplot(fig)
            plt.close(fig)
        except Exception:
            st.info(f"Gagal parse tanggal pada kolom `{date_col}`.")
    else:
        st.info("Tidak menemukan kolom tanggal otomatis di raw dataset.")


    col1, col2 = st.columns(2)
    with col1:
        rating_col = detect_rating_column(raw_df)
        if rating_col:
            st.write("Distribusi rating bintang:")
            fig, ax = plt.subplots(figsize=(5,3))
            raw_df[rating_col].dropna().astype(int).value_counts().sort_index().plot(kind='bar', ax=ax)
            ax.set_xlabel("Rating")
            ax.set_ylabel("Jumlah")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Tidak menemukan kolom rating (1-5) di raw dataset.")

        if text_col_raw:
            st.write("Histogram: panjang teks ulasan (raw)")
            lens = raw_df[text_col_raw].astype(str).map(len)
            fig, ax = plt.subplots(figsize=(5,3))
            ax.hist(lens.dropna(), bins=30)
            ax.set_xlabel("Panjang (karakter)")
            ax.set_ylabel("Jumlah")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Tidak ada kolom teks untuk menghitung panjang ulasan.")

    with col2:
        st.write("Wordcloud (raw) — sebelum cleaning")
        if text_col_raw:
            quick_wordcloud(raw_df[text_col_raw], title="Wordcloud (raw)")
        else:
            st.info("Tidak ada kolom teks untuk wordcloud.")


def render_clean_overview(clean_df):
    text_col_clean, _ = detect_text_and_label_columns(clean_df)
    st.write("Kolom teks terdeteksi:", text_col_clean)
    st.write("Penjelasan tahapan cleaning yang disarankan (ditampilkan di UI):")
    st.markdown("""
    - lowercasing  
    - remove punctuation  
    - remove stopwords  
    - remove emojis & URLs  
    - tokenizing  
    - stemming/lemmatizing
    """)

    if raw_df is not None and text_col_clean is not None:
        try:
            text_col_raw, _ = detect_text_and_label_columns(raw_df)
            before_len = raw_df[text_col_raw].astype(str).map(lambda s: len(s))
            after_len = clean_df[text_col_clean].astype(str).map(lambda s: len(s))
            df_comp = pd.DataFrame({'before': before_len, 'after': after_len}).dropna().reset_index(drop=True)
            st.write("Perbandingan panjang teks sebelum vs sesudah cleaning (boxplot):")
            fig, ax = plt.subplots(figsize=(6,3))
            ax.boxplot([df_comp['before'].clip(upper=1000), df_comp['after'].clip(upper=1000)], labels=['before','after'])
            ax.set_ylabel("Panjang teks (karakter), dipotong 1000")
            st.pyplot(fig)
            plt.close(fig)
            st.write("Perbandingan jumlah kata rata-rata:")
            st.write(f"Rata-rata sebelum: {int(df_comp['before'].mean())} | setelah: {int(df_comp['after'].mean())}")
        except Exception:
            st.info("Gagal melakukan perbandingan panjang teks antara raw & clean.")
    else:
        st.info("Untuk perbandingan panjang teks, kedua dataset raw & clean perlu tersedia dan kolom teks terdeteksi.")

    st.write("Jumlah ulasan yang dibuang (jika ada):")
    if raw_df is not None:
        dropped = len(raw_df) - len(clean_df)
        st.write(f"Jumlah baris raw - cleaned = {dropped} (positif berarti ada ulasan yg dibuang)")
    else:
        st.write("Tidak bisa hitung karena raw dataset tidak tersedia.")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Wordcloud (cleaned)")
        if text_col_clean:
            quick_wordcloud(clean_df[text_col_clean], title="Wordcloud (cleaned)")
        else:
            st.info("Kolom teks tidak terdeteksi di cleaned dataset.")
    with col2:
        st.write("Top frequent words (cleaned)")
        if text_col_clean:
            tw = top_n_words(clean_df[text_col_clean], n=20)
            st.bar_chart(tw.set_index('word')['count'])
        else:
            st.info("Kolom teks tidak terdeteksi di cleaned dataset.")


def render_labeled_overview(labeled_df):
    text_col_label, label_col = detect_text_and_label_columns(labeled_df)
    st.write("Kolom teks terdeteksi:", text_col_label)
    st.write("Kolom label terdeteksi:", label_col)

    if label_col:
        st.write("Distribusi label:")
        vc = labeled_df[label_col].value_counts()
        st.bar_chart(vc)
        st.write("Apakah dataset imbalance?:")
        most = vc.max()
        least = vc.min()
        if most > 2*least:
            st.warning("Terlihat imbalance (kelas terbesar > 2x kelas terkecil). Pertimbangkan strategi sampling / class_weight.")
        else:
            st.success("Seimbang relatif.")
    else:
        st.info("Kolom label tidak terdeteksi otomatis.")

    st.write("**C.2. Visualisasi yang direkomendasikan**")
    if label_col and text_col_label:
        st.write("Top words per label:")
        labels = labeled_df[label_col].unique()
        cols = st.columns(len(labels))
        for i, lab in enumerate(sorted(labels)):
            with cols[i]:
                st.write(f"Top kata untuk label: {lab}")
                sub = labeled_df[labeled_df[label_col] == lab]
                tw = top_n_words(sub[text_col_label], n=15)
                st.bar_chart(tw.set_index('word')['count'])
        st.write("Wordcloud per label:")
        for lab in sorted(labels):
            st.write(f"Label: {lab}")
            quick_wordcloud(labeled_df[labeled_df[label_col] == lab][text_col_label], title=f"Wordcloud - {lab}")
    else:
        st.info("Untuk analisis kata per label, diperlukan kolom teks & label yang terdeteksi.")


# ---- Main content: role-based ----
render_navbar_html = """
<div class='custom-navbar'>
  <div class='nav-title'>
    <div class='nav-logo'>H</div>
    <div style='line-height:1;'>
      <div style='font-size:18px; font-weight:800; color:#0B1220;'>Perbandingan PAC vs ComplementNB</div>
      <div style='font-size:13px; color:#475569; margin-top:2px;'>Project Mini • Sentimen Ulasan Halodoc</div>
    </div>
  </div>
  <div style='text-align:right;'>
    <div style='font-size:13px; color:#475569;'>edited by <b>izzaaa</b></div>
  </div>
</div>
"""



if access_role == "peneliti":
    # --- ORIGINAL TABS FOR RESEARCHER (keempat tab seperti sebelumya) ---
    tabs = st.tabs(["Preprocessing", "Data", "Evaluation", "Predict"])

    # Overview tab: docs + run preprocessing/notebook
    # ---- Preprocessing Notebook (mengganti Overview) ----
    with tabs[0]:
        st.header("Preprocessing Notebook (Interactive)")
        st.markdown("""
        Gunakan panel ini untuk menjalankan **preprocessing** (run_preprocessing) terhadap dataset lama
        atau dataset baru yang kamu upload. Tampilan mirip notebook: ada editor kode (bisa diedit),
        tombol **Run**, output log, dan tabel hasil preprocessing.
        """)

        # --------------------------- 1) Dataset Source (vertical) ---------------------------
        st.subheader("1. Sumber Dataset")
        ds_choice = st.selectbox(
            "Pilih dataset sumber:",
            ["existing (assets/data)", "upload new CSV"],
            help="Pilih dataset existing dari project atau upload file CSV baru."
        )

        chosen_path = None

        # helper: jika file punya kolom 'label', tulis salinan sementara tanpa kolom label
        def _ensure_no_label_and_return_path(path):
            try:
                df_check = pd.read_csv(path)
            except Exception:
                return path
            if 'label' in df_check.columns:
                base = os.path.basename(path)
                tmp_name = f"tmp_no_label__{base}"
                tmp_path = os.path.join(DATA_DIR, tmp_name)
                try:
                    os.makedirs(DATA_DIR, exist_ok=True)
                    df_check.drop(columns=['label'], errors='ignore').to_csv(tmp_path, index=False)
                    return tmp_path
                except Exception:
                    return path
            return path

        # final path that akan dipakai untuk run_preprocessing (harus raw/without label)
        preproc_input_path = None

        if ds_choice == "existing":
            existing_options = []
            if RAW_PATH:
                existing_options.append(("raw", RAW_PATH))
            if CLEAN_PATH:
                existing_options.append(("clean", CLEAN_PATH))
            if LABELED_PATH:
                existing_options.append(("labeled", LABELED_PATH))

            if existing_options:
                pick_key = st.selectbox(
                    "Pilih file existing:",
                    options=[p for (_, p) in existing_options],
                    format_func=lambda p: os.path.relpath(p, BASE_DIR)
                )
                chosen_path = pick_key
                st.write("Preview dari file terpilih:")
                try:
                    preview_df = load_csv(chosen_path)
                    st.dataframe(preview_df.head(6), use_container_width=True)
                except Exception as e:
                    st.warning(f"Gagal muat preview: {e}")

                # pastikan kita pakai salinan tanpa kolom label jika perlu
                preproc_input_path = _ensure_no_label_and_return_path(chosen_path)
                if preproc_input_path != chosen_path:
                    st.info("File terpilih memiliki kolom 'label' — akan digunakan salinan sementara tanpa label untuk preprocessing.")
            else:
                st.info("Tidak ada dataset existing yang terdeteksi di assets/data.")
        else:
            uploaded = st.file_uploader("Upload CSV baru (file akan disimpan ke assets/data)", type=["csv"], accept_multiple_files=False)
            if uploaded is not None:
                try:
                    os.makedirs(DATA_DIR, exist_ok=True)
                    save_name = st.text_input("Nama file untuk disimpan (di assets/data):", value=f"uploaded_{uploaded.name}")
                    if st.button("Simpan uploaded file", key="save_upload_btn"):
                        out_path = os.path.join(DATA_DIR, save_name)
                        with open(out_path, "wb") as fout:
                            fout.write(uploaded.getbuffer())
                        st.success(f"File tersimpan: {out_path}")
                        chosen_path = out_path
                        try:
                            df_preview = pd.read_csv(out_path)
                            st.dataframe(df_preview.head(6), use_container_width=True)
                        except Exception as e:
                            st.warning(f"Gagal baca CSV yang diupload: {e}")

                        # pastikan kita pakai salinan tanpa kolom label jika perlu
                        preproc_input_path = _ensure_no_label_and_return_path(chosen_path)
                        if preproc_input_path != chosen_path:
                            st.info("Uploaded file memiliki kolom 'label' — akan digunakan salinan sementara tanpa label untuk preprocessing.")
                except Exception as e:
                    st.error(f"Gagal simpan uploaded file: {e}")

        # fallback: jika preproc_input_path belum ditentukan, pilih RAW_PATH atau chosen_path atau default guess
        if preproc_input_path is None:
            if RAW_PATH:
                preproc_input_path = _ensure_no_label_and_return_path(RAW_PATH)
            elif chosen_path:
                preproc_input_path = _ensure_no_label_and_return_path(chosen_path)
            else:
                preproc_input_path = os.path.join(DATA_DIR, 'halodocreview.csv')

        st.markdown(f"**Path yang akan dipakai untuk preprocessing (raw):** `{preproc_input_path}`")
        st.markdown("---")

        # --------------------------- 2) Code Editor ---------------------------
        st.subheader("2. Editor Kode (bisa diedit)")
        st.markdown("Edit kode di bawah lalu klik **Run**. Default memanggil `run_preprocessing` dari `preprocessing.py`.")

        default_path_example = preproc_input_path
        default_code = f"""# Contoh: panggil run_preprocessing untuk file yang dipilih
    # Kamu boleh mengedit argumen (do_stopword / do_stem / label_mapping / dst.)
    from pathlib import Path
    # input path (ganti jika perlu)
    input_csv = r\"{default_path_example}\"

    # Panggil run_preprocessing (pastikan preprocessing.py di root project)
    res = run_preprocessing(
        input_csv=input_csv,
        output_clean_csv=os.path.join(DATA_DIR, 'halodocclean_from_notebook.csv'),
        output_labeled_csv=os.path.join(DATA_DIR, 'halodoclabelled_from_notebook.csv'),
        do_stopword=True,
        do_stem=False,
        label_from_rating_flag=True,
        label_mapping='3way',
        save_intermediate=True
    )

    # Jika ingin menampilkan hasil langsung sebagai DataFrame di variable 'result_df', uncomment di bawah:
    # if res.get('cleaned_csv'):
    #     import pandas as pd
    #     result_df = pd.read_csv(res['cleaned_csv'])
    """
        user_code = st.text_area("Code cell", value=default_code, height=300, key="preproc_code_editor")
        st.markdown("Tips: biarkan `res = run_preprocessing(...)` ada agar hasil disimpan dan `res` tersedia untuk ditampilkan.")

        col_run1, col_run2 = st.columns([1, 1])
        with col_run1:
            run_btn = st.button("Run", key="run_preproc_runbtn")
        with col_run2:
            exec_btn = st.button("Run (exec user code)", key="run_preproc_execbtn", help="Eksekusi kode apa pun yang ada di editor (lebih fleksibel).")

        st.markdown("---")

        st.subheader("3. Output Eksekusi")
        log_box = st.empty()
        result_box = st.empty()
        table_box = st.empty()

        # Helper: dynamic import preprocessing.run_preprocessing if not imported
        preproc_mod = None
        try:
            import preprocessing as preproc_mod  # normal import if file on path
        except Exception:
            try:
                spec = importlib.util.spec_from_file_location("preproc_module", os.path.join(BASE_DIR, "preprocessing.py"))
                modtmp = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(modtmp)
                preproc_mod = modtmp
            except Exception:
                preproc_mod = None

        # Ensure Path name available for exec namespace
        from pathlib import Path

        # Prepare namespace for exec
        exec_ns = {
            'run_preprocessing': getattr(preproc_mod, 'run_preprocessing', None),
            'os': os,
            'pd': pd,
            'DATA_DIR': DATA_DIR,
            'BASE_DIR': BASE_DIR,
            'Path': Path,
        }

        # Execution logic
        if run_btn or exec_btn:
            code_to_run = user_code

            if run_btn and exec_ns['run_preprocessing'] is None:
                st.error("Tidak menemukan `run_preprocessing` di preprocessing.py. Pastikan file preprocessing.py ada di root project.")
            else:
                import io, contextlib, traceback
                buf = io.StringIO()
                try:
                    with st.spinner("Menjalankan preprocessing..."):
                        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                            exec(code_to_run, exec_ns)
                except Exception:
                    tb = traceback.format_exc()
                    buf.write("\n=== EXCEPTION ===\n")
                    buf.write(tb)
                finally:
                    out_text = buf.getvalue()
                    if out_text.strip():
                        log_box.code(out_text)
                    else:
                        log_box.info("Selesai — tidak ada output tekstual dari eksekusi.")

                    # show result_df if present
                    if 'result_df' in exec_ns and isinstance(exec_ns['result_df'], (pd.DataFrame,)):
                        try:
                            df_show = exec_ns['result_df']
                            table_box.dataframe(df_show.head(200), use_container_width=True)
                            csv_bytes = df_show.to_csv(index=False).encode('utf-8')
                            st.download_button("Download result_df (CSV)", csv_bytes, file_name="result_df_preproc.csv")
                        except Exception as e:
                            st.warning(f"Gagal tampilkan result_df: {e}")

                    # show 'res' dict (run_preprocessing return) if present
                    elif 'res' in exec_ns and isinstance(exec_ns['res'], dict):
                        res = exec_ns['res']
                        try:
                            stats = res.get('stats', {})
                            result_box.write("Returned (summary):")
                            # show cleaned/labeled paths and stats
                            result_box.write({k: v for k, v in res.items() if k != 'stats'})
                            result_box.write("Stats:")
                            result_box.write(stats)
                        except Exception:
                            result_box.write(str(res))

                        # try load cleaned_csv if present
                        cleaned_path = res.get('cleaned_csv')
                        if cleaned_path:
                            try:
                                cleaned_df = load_csv(cleaned_path)
                                table_box.dataframe(cleaned_df.head(200), use_container_width=True)
                                csv_bytes = cleaned_df.to_csv(index=False).encode('utf-8')
                                st.download_button("Download cleaned CSV", csv_bytes, file_name=os.path.basename(cleaned_path))
                            except Exception as e:
                                st.warning(f"Gagal muat cleaned CSV dari path {cleaned_path}: {e}")

                        labeled_path = res.get('labeled_csv')
                        if labeled_path:
                            try:
                                labeled_df_preview = load_csv(labeled_path)
                                result_box.write("Labeled preview:")
                                result_box.dataframe(labeled_df_preview.head(30), use_container_width=True)
                                csv_bytes2 = labeled_df_preview.to_csv(index=False).encode('utf-8')
                                st.download_button("Download labeled CSV", csv_bytes2, file_name=os.path.basename(labeled_path))
                            except Exception as e:
                                st.warning(f"Gagal muat labeled CSV dari path {labeled_path}: {e}")
                    else:
                        result_box.info("Tidak ada objek `res` atau `result_df` yang dihasilkan. Jika ingin struktur hasil otomatis, biarkan kode default (memanggil run_preprocessing) tidak dihapus.")
    pass

    '''-------------------------------------------------------------------------------------------------------------------------------------------------'''
    # ----------------- Data  -----------------
    with tabs[1]:
        st.header("Dataset")

        if labeled_df is None and clean_df is None and raw_df is None:
            st.warning("Tidak ada dataset yang bisa ditampilkan. Pastikan CSV tersedia di /data")
        else:
            options = ["raw", "clean", "labeled"]
            labels = {"raw": "Raw", "clean": "Clean (preprocessed)", "labeled": "Labeled (full)"}
            ds_choice = st.selectbox("Pilih dataset untuk ditampilkan:", options, format_func=lambda x: labels.get(x, x), key="ds_selectbox")

            if ds_choice == "raw":
                selected_df = raw_df
                selected_name = "Raw dataset"
            elif ds_choice == "clean":
                selected_df = clean_df
                selected_name = "Cleaned dataset"
            else:
                selected_df = labeled_df
                selected_name = "Labeled dataset"

            st.subheader(f"Info: {labels.get(ds_choice)}")
            if selected_df is None:
                st.info(f"{labels.get(ds_choice)} tidak tersedia. Silakan letakkan file CSV yang sesuai di folder /data.")
            else:
                st.write("Jumlah baris:", len(selected_df))
                st.write("Nama kolom:")
                st.json(list(selected_df.columns))

            st.markdown("---")

            

            # Render dataset-specific overview (moved from previous Overview tab)
            if ds_choice == 'raw' and selected_df is not None:
                render_raw_overview(selected_df)
            elif ds_choice == 'clean' and selected_df is not None:
                render_clean_overview(selected_df)
            elif ds_choice == 'labeled' and selected_df is not None:
                render_labeled_overview(selected_df)

            st.markdown("---")
            st.subheader(f"Contoh baris dari {labels.get(ds_choice)}")
            if selected_df is not None:
                st.dataframe(selected_df.sample(min(200, len(selected_df))).reset_index(drop=True), key="sample_df")
    pass


    '''-------------------------------------------------------------------------------------------------------------------------------------------------'''
    # ----------------- Evaluation -----------------
    with tabs[2]:
        st.header("Evaluasi & Perbandingan")

        if labeled_df is None:
            st.warning("Butuh labeled dataset untuk evaluasi. Upload atau taruh halodoclabelled.csv di /data")
        elif (not pac_model and not cnb_model and not vectorizer):
            st.warning("Butuh minimal satu model (.joblib/.pkl) dan/atau vectorizer untuk evaluasi")
        else:
            st.markdown("**Pengaturan evaluasi**")

            # Layout input rapi: slider + random state di satu baris
            col_a, col_b, col_c = st.columns([3, 1, 1])
            with col_a:
                test_size = st.slider(
                    "Test set size (proporsi)",
                    min_value=0.05, max_value=0.5, value=0.2, step=0.05,
                    help="Proporsi data yang dialokasikan ke test set. Disarankan >= 0.10 untuk evaluasi stabil.",
                    key="eval_test_size"
                )
            with col_b:
                rand = st.number_input(
                    "Random state",
                    min_value=0, max_value=9999, value=42, step=1,
                    help="Seed untuk pembagian data (agar reproducible). Gunakan angka tetap saat membandingkan model.",
                    key="eval_random_state"
                )
            with col_c:
                disabled_run = test_size < 0.1
                if disabled_run:
                    st.caption("Test size terlalu kecil (< 0.10).")
                run_eval = st.button("Jalankan Evaluasi", disabled=disabled_run, key="run_eval_btn")

            with st.expander("Penjelasan singkat: Test size & Random state", expanded=False):
                st.markdown("""
                - **Test size**: proporsi data yang dijadikan sebagai test set. Nilai umum: **0.20** (20%).\
                Jangan gunakan terlalu kecil (< 0.10) karena hasil evaluasi tidak stabil, terutama bila dataset memiliki beberapa kelas.
                - **Random state**: seed untuk pembagian acak. Gunakan angka tetap (mis. 42) agar pembagian sama tiap run sehingga perbandingan model adil.
                """)

            st.caption("Referensi notebook (lokal): notebooks/halodoc.ipynb")

            if run_eval:
                # basic guard on test_size
                if test_size < 0.1:
                    st.error("Test size kurang dari 0.10 — evaluasi dibatalkan. Pilih test size >= 0.10.")
                    st.stop()

                # detect columns
                text_col, label_col = detect_text_and_label_columns(labeled_df)
                if text_col is None:
                    st.error("Tidak menemukan kolom teks di labeled dataset. Tambahkan kolom yang berisi teks ulasan.")
                if label_col is None:
                    st.error("Tidak menemukan kolom label di labeled dataset. Tambahkan kolom label (mis. 'label'/'sentiment').")
                if text_col is None or label_col is None:
                    st.stop()

                # prepare X, y and ensure y as string for safe handling
                X_full = labeled_df[text_col].astype(str)
                y_full = labeled_df[label_col].astype(str)

                # stratify guard (use y_full which is string)
                vc = y_full.value_counts()
                if vc.min() < 2:
                    st.warning("Salah satu kelas memiliki kurang dari 2 contoh; stratify di-nonaktifkan untuk menghindari error.")
                    stratify_arg = None
                else:
                    stratify_arg = y_full

                # split
                with st.spinner("Menjalankan train/test split..."):
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_full, y_full, test_size=test_size, random_state=int(rand), stratify=stratify_arg
                    )

                # Prepare a helper to run prediction per-model (handles Pipeline vs classifier+vectorizer)
                def predict_with_model(model, is_pipeline, texts, vectorizer_local):
                    """
                    texts: iterable of raw strings
                    If is_pipeline: call model.predict(texts)
                    Else: if vectorizer_local available, transform then model.predict(tfidf)
                    Else: try model.predict(texts) and return
                    """
                    if model is None:
                        return None
                    try:
                        if is_pipeline:
                            return pd.Series(model.predict(list(texts))).astype(str).reset_index(drop=True)
                        else:
                            if vectorizer_local is not None:
                                X_tfidf_local = vectorizer_local.transform(list(texts))
                                return pd.Series(model.predict(X_tfidf_local)).astype(str).reset_index(drop=True)
                            else:
                                # try predict raw texts (may fail)
                                return pd.Series(model.predict(list(texts))).astype(str).reset_index(drop=True)
                    except Exception as e:
                        st.warning(f"Prediction failed for model ({getattr(model, '__class__', None)}): {e}")
                        # return series of None to keep downstream logic consistent
                        return pd.Series([None]*len(list(texts))).astype(object).reset_index(drop=True)

                # run predictions only if models exist; store preds as strings for safety
                results = {}
                # if neither pipeline present and vectorizer is None -> can't do classifier-only predictions
                for name, model, is_pl in [('PAC', pac_model, pac_is_pipeline), ('CNB', cnb_model, cnb_is_pipeline)]:
                    if model is not None:
                        y_pred = predict_with_model(model, is_pl, X_test, vectorizer)
                        results[name] = {'y_pred': y_pred}

                # If no model produced predictions, inform and stop
                if len(results) == 0:
                    st.warning("Tidak ada prediksi karena tidak ada model yang berhasil memprediksi.")
                    st.stop()

                # evaluate safely using string labels
                y_test_str = pd.Series(y_test).astype(str).reset_index(drop=True)

                # compute accuracies
                for name, d in results.items():
                    y_pred_str = d['y_pred']
                    try:
                        acc = accuracy_score(y_test_str, y_pred_str)
                    except Exception:
                        acc = float((y_test_str == y_pred_str).mean())
                    results[name]['acc'] = acc
                    results[name]['y_pred_str'] = y_pred_str

                # Display summary metrics
                st.subheader("Hasil Ringkasan")
                metric_cols = st.columns(len(results))
                for i, (name, d) in enumerate(results.items()):
                    metric_cols[i].metric(f"Akurasi ({name})", f"{d['acc']*100:.2f}%")

                # Detailed metrics (precision/recall/f1) and reports
                from sklearn.metrics import precision_recall_fscore_support
                details_expander = st.expander("Tampilkan metrik lengkap (precision/recall/f1) per model", expanded=False)
                with details_expander:
                    for name, d in results.items():
                        st.markdown(f"**{name}**")
                        try:
                            p, r, f1, _ = precision_recall_fscore_support(y_test_str, d['y_pred_str'], average='macro', zero_division=0)
                            st.write({"precision_macro": round(p,4), "recall_macro": round(r,4), "f1_macro": round(f1,4)})
                        except Exception as e:
                            st.warning(f"Gagal hitung precision/recall/f1 untuk {name}: {e}")

                                # ==================================================
                # Detail & Confusion Matrix — SIDE BY SIDE (PAC | CNB)
                # ==================================================
                st.markdown("---")
                st.subheader("Detail Evaluasi per Model")

                col_pac, col_cnb = st.columns(2)

                # ---------- PAC (KIRI) ----------
                with col_pac:
                    if "PAC" in results:
                        d = results["PAC"]
                        st.markdown(f"### Detail: PAC\n(kolom teks: {text_col}, kolom label: {label_col})")
                        try:
                            st.text(classification_report(y_test_str, d['y_pred_str'], zero_division=0))
                        except Exception as e:
                            st.warning(f"Gagal membuat classification report untuk PAC: {e}")

                        try:
                            labels_union = np.unique(pd.concat([y_test_str, d['y_pred_str']]).values)
                            cm = confusion_matrix(y_test_str, d['y_pred_str'], labels=labels_union)
                            st.markdown("**Confusion Matrix (PAC)**")
                            plot_confusion(cm, labels=labels_union)
                        except Exception as e:
                            st.warning(f"Gagal membuat confusion matrix PAC: {e}")

                # ---------- CNB (KANAN) ----------
                with col_cnb:
                    if "CNB" in results:
                        d = results["CNB"]
                        st.markdown(f"### Detail: CNB\n(kolom teks: {text_col}, kolom label: {label_col})")
                        try:
                            st.text(classification_report(y_test_str, d['y_pred_str'], zero_division=0))
                        except Exception as e:
                            st.warning(f"Gagal membuat classification report untuk CNB: {e}")

                        try:
                            labels_union = np.unique(pd.concat([y_test_str, d['y_pred_str']]).values)
                            cm = confusion_matrix(y_test_str, d['y_pred_str'], labels=labels_union)
                            st.markdown("**Confusion Matrix (CNB)**")
                            plot_confusion(cm, labels=labels_union)
                        except Exception as e:
                            st.warning(f"Gagal membuat confusion matrix CNB: {e}")


                # Side-by-side compare table if both present
                present_models = list(results.keys())
                if len(present_models) >= 2:
                    # choose first two present to compare (PAC vs CNB usually)
                    keys = present_models[:2]
                    compare_df = pd.DataFrame({
                        'text': X_test.reset_index(drop=True),
                        'true': y_test_str,
                        f'{keys[0].lower()}_pred': results[keys[0]]['y_pred_str'],
                        f'{keys[1].lower()}_pred': results[keys[1]]['y_pred_str']
                    })
                    st.subheader("Contoh prediksi (sample)")
                    st.dataframe(compare_df.sample(min(50, len(compare_df))))
    pass


    # ----------------- Predict -----------------
    # ----------------- Predict (simplified: use only 'labeled' as source) -----------------
    # ----------------- Predict (fixed & cleaned) -----------------
    with tabs[3]:
        st.header("Prediksi Ulasan Baru")
        st.markdown("Masukkan satu atau beberapa ulasan (satu per baris). Hasil akan ditampilkan untuk PAC dan ComplementNB jika tersedia.")

        # ================
        # Preview Labeled (configurable)
        # ================
        st.subheader("Preview Labeled Dataset (untuk referensi)")
        if labeled_df is not None:
            n_preview = st.number_input(
                "Jumlah baris yang ditampilkan",
                min_value=10,
                max_value=min(5000, len(labeled_df)),
                value=100,
                step=10,
                help="Menampilkan sejumlah baris dari labeled dataset untuk referensi"
            )
            # Detect columns and show preview
            try:
                text_col_src, label_col_src = detect_text_and_label_columns(labeled_df)
                # Tampilkan hanya kolom content + label
                preview_cols = [text_col_src, label_col_src]
                st.dataframe(labeled_df[preview_cols].head(int(n_preview)), height=300, use_container_width=True)

                src_df = labeled_df
            except Exception as e:
                st.warning(f"Gagal preview labeled dataset: {e}")
                src_df = None
                text_col_src = None
                label_col_src = None
        else:
            st.info("Labeled dataset tidak ditemukan — preview tidak tersedia.")
            src_df = None
            text_col_src = None
            label_col_src = None

        # ---- user input ----
        user_input = st.text_area("Ulasan (satu per baris)", height=150, key="predict_input_v2")
        predict_button = st.button("Prediksi", key="predict_button_v2")

        # helper to render colored boxes
        def _make_box_html(title, label_value, color, conf, status):
            conf_html = f"<div style='font-size:12px; opacity:0.95;'>Confidence: {conf}</div>" if conf is not None else ""
            status_html = f"<div style='margin-top:6px; font-size:13px; font-weight:600;'>Status: {status}</div>"
            html = f"""
            <div style="border-radius:10px; padding:12px; background:{color}; color:#fff; min-height:70px;">
            <div style="font-weight:700; font-size:15px;">{title}</div>
            <div style="margin-top:6px; font-size:14px;">Label: <b>{label_value}</b></div>
            {conf_html}
            {status_html}
            </div>
            """
            return html

        # ---- run prediction when button pressed ----
        if predict_button:
            if not user_input.strip():
                st.warning("Tulis minimal satu ulasan")
            else:
                texts = [t.strip() for t in user_input.split('\n') if t.strip()]

                # Build deterministic label->color mapping based on labeled_df (fallback default if missing)
                default_palette = ['#EF4444', '#93C5FD', '#16A34A', '#F97316', '#7C3AED', '#06B6D4']
                label_colors = {}
                labels_ordered = []
                # after labels_ordered computed
                forced_map = {"0": "#EF4444", "1": "#93C5FD", "2": "#16A34A"}
                for lab in labels_ordered:
                    if str(lab) in forced_map:
                        label_colors[str(lab)] = forced_map[str(lab)]

                if src_df is not None and label_col_src:
                    try:
                        unique_raw = pd.Series(src_df[label_col_src].dropna().astype(str).unique())
                        unique_list = [u.strip() for u in unique_raw.tolist()]
                        try:
                            labels_ordered = sorted(unique_list, key=lambda x: int(float(x)))
                        except Exception:
                            labels_ordered = sorted(unique_list)
                        for i, lab in enumerate(labels_ordered):
                            label_colors[str(lab)] = default_palette[i % len(default_palette)]
                    except Exception:
                        label_colors = {}
                        labels_ordered = []

                # fallback if no labels discovered
                if not labels_ordered:
                    labels_ordered = ["0", "1", "2"]
                    label_colors = {"0": "#ef4444", "1": "#1e90ff", "2": "#16a34a"}

                # Build text -> true_label lookup from labeled_df
                text_true_map = {}
                if src_df is not None and text_col_src and label_col_src:
                    lookup = {}
                    ser_text = src_df[text_col_src].dropna().astype(str)
                    ser_label = src_df[label_col_src].astype(str)
                    for t_raw, l_raw in zip(ser_text.values, ser_label.values):
                        key = t_raw.strip().lower()
                        if key not in lookup:
                            lookup[key] = l_raw.strip()
                    for t in texts:
                        text_true_map[t] = lookup.get(t.strip().lower(), None)
                else:
                    for t in texts:
                        text_true_map[t] = None

                # Prediction helper (pipeline vs non-pipeline logic)
                def _get_proba_from_pipeline(pipeline, texts):
                    try:
                        if hasattr(pipeline, "predict_proba"):
                            return pipeline.predict_proba(texts)
                    except Exception:
                        pass
                    try:
                        for step_name in getattr(pipeline, 'named_steps', {}):
                            step = pipeline.named_steps.get(step_name)
                            if step is None:
                                continue
                            if hasattr(step, "predict_proba") and step_name not in ("tfidf", "vectorizer", "preproc"):
                                try:
                                    if 'tfidf' in pipeline.named_steps:
                                        X = pipeline.named_steps['tfidf'].transform(texts)
                                    else:
                                        X = None
                                    if X is not None:
                                        return step.predict_proba(X)
                                except Exception:
                                    continue
                    except Exception:
                        pass
                    return None

                def predict_single(model, is_pipeline, texts, vectorizer_local):
                    if model is None:
                        return None, None
                    try:
                        if is_pipeline:
                            preds = list(model.predict(texts))
                            proba = _get_proba_from_pipeline(model, texts)
                            return preds, proba
                        else:
                            if vectorizer_local is not None:
                                X_tfidf_local = vectorizer_local.transform(texts)
                                preds = list(model.predict(X_tfidf_local))
                                proba = None
                                if hasattr(model, 'predict_proba'):
                                    try:
                                        proba = model.predict_proba(X_tfidf_local)
                                    except Exception:
                                        proba = None
                                return preds, proba
                            else:
                                preds = list(model.predict(texts))
                                proba = None
                                if hasattr(model, 'predict_proba'):
                                    try:
                                        proba = model.predict_proba(texts)
                                    except Exception:
                                        proba = None
                                return preds, proba
                    except Exception as e:
                        st.warning(f"Prediction error: {e}")
                        return [None]*len(texts), None

                pac_preds, pac_proba = predict_single(pac_model, pac_is_pipeline, texts, vectorizer)
                cnb_preds, cnb_proba = predict_single(cnb_model, cnb_is_pipeline, texts, vectorizer)

                # ---- Legend (display) ----
                with st.container():
                    st.markdown("**Legenda warna label (sumber: labeled dataset)**")

                    label_name_map = {
                        "0": "Negative",
                        "1": "Neutral",
                        "2": "Positive"
                    }

                    legend_cols = st.columns(3)
                    idx = 0
                    for lab in labels_ordered:
                        col = label_colors.get(str(lab), "#374151")
                        readable = label_name_map.get(str(lab), lab)  # jika bukan 0/1/2 tetap tampil default

                        with legend_cols[idx % 3]:
                            st.markdown(
                                f"""
                                <div style='display:flex; align-items:center; gap:8px;'>
                                    <div style='width:14px; height:14px; background:{col}; border-radius:3px;'></div>
                                    <span><b>{lab}</b> — {readable}</span>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        idx += 1

                st.markdown("---")
                st.subheader("Visualisasi Hasil (True | PAC | CNB)")

                results_rows = []
                for i, txt in enumerate(texts):
                    true_label = text_true_map.get(txt, None)
                    true_key = str(true_label).strip() if true_label is not None else None

                    pac_p_raw = pac_preds[i] if (pac_preds is not None and i < len(pac_preds)) else None
                    cnb_p_raw = cnb_preds[i] if (cnb_preds is not None and i < len(cnb_preds)) else None
                    pac_p = str(pac_p_raw).strip() if pac_p_raw is not None else None
                    cnb_p = str(cnb_p_raw).strip() if cnb_p_raw is not None else None

                    pac_conf = None
                    if pac_proba is not None and i < len(pac_proba):
                        try:
                            pac_conf = float(np.max(pac_proba[i]))
                        except Exception:
                            pac_conf = None
                    cnb_conf = None
                    if cnb_proba is not None and i < len(cnb_proba):
                        try:
                            cnb_conf = float(np.max(cnb_proba[i]))
                        except Exception:
                            cnb_conf = None

                    true_color = label_colors.get(true_key, "#374151") if true_key is not None else "#374151"
                    pac_color = label_colors.get(pac_p, "#374151") if pac_p is not None else "#374151"
                    cnb_color = label_colors.get(cnb_p, "#374151") if cnb_p is not None else "#374151"

                    pac_status = "Unknown"
                    cnb_status = "Unknown"
                    if true_label is None:
                        pac_status = "Unknown"
                        cnb_status = "Unknown"
                    else:
                        pac_status = "Correct" if pac_p == str(true_label).strip() else "Wrong"
                        cnb_status = "Correct" if cnb_p == str(true_label).strip() else "Wrong"

                    row_cols = st.columns([0.6, 1, 1, 1])  # left text + true + pac + cnb
                    with row_cols[0]:
                        st.markdown(f"**Ulasan #{i+1}**")
                        st.write(txt)
                        if true_label is not None:
                            st.caption(f"True label (from labeled dataset): {true_label}")
                        else:
                            st.caption("True label: (not found in labeled dataset)")

                    with row_cols[1]:
                        html_true = _make_box_html("True (ground truth)", true_label if true_label is not None else "Unknown", true_color, None, "Reference")
                        st.markdown(html_true, unsafe_allow_html=True)

                    with row_cols[2]:
                        if pac_model is not None:
                            html_pac = _make_box_html("PAC", pac_p if pac_p is not None else "None", pac_color, pac_conf, pac_status)
                            st.markdown(html_pac, unsafe_allow_html=True)
                        else:
                            st.info("PAC not available")

                    with row_cols[3]:
                        if cnb_model is not None:
                            html_cnb = _make_box_html("ComplementNB", cnb_p if cnb_p is not None else "None", cnb_color, cnb_conf, cnb_status)
                            st.markdown(html_cnb, unsafe_allow_html=True)
                        else:
                            st.info("ComplementNB not available")

                    results_rows.append({
                        "text": txt,
                        "true_label": true_label,
                        "pac_pred": pac_p,
                        "pac_conf": pac_conf,
                        "cnb_pred": cnb_p,
                        "cnb_conf": cnb_conf
                    })

                st.success("Selesai — lihat kotak warna di atas untuk ringkasan visual. Scroll ke atas untuk mengubah teks & prediksi ulang.")
    pass



else:
    # ===========================================
    #            MODE PENGGUNA (SIMPLE UI)
    # ===========================================
    import pandas as pd
    import json

    st.title("Dokumentasi Pengguna")
    st.markdown(
        "Halaman ini disederhanakan untuk end-user. "
        "Kamu dapat melihat tabel data mentah, tabel berlabel, ringkasan EDA sederhana, "
        "dan hasil evaluasi model (PAC vs ComplementNB)."
    )

    # -------------------------
    # helper untuk menemukan file dataset
    # -------------------------
    def find_first_existing(paths):
        for p in paths:
            if os.path.exists(p):
                return p
        return None

    # kemungkinan lokasi file (sesuaikan bila beda)
    raw_candidates = [
        os.path.join(BASE_DIR, "data", "halodocreview.csv"),
        os.path.join(BASE_DIR, "data", "halodoc_raw.csv"),
        os.path.join(BASE_DIR, "halodocreview.csv"),
        os.path.join(BASE_DIR, "assets", "data", "halodocreview.csv"),
    ]
    labelled_candidates = [
        os.path.join(BASE_DIR, "data", "halodoclabelled.csv"),
        os.path.join(BASE_DIR, "data", "halodocclean.csv"),
        os.path.join(BASE_DIR, "halodoclabelled.csv"),
        os.path.join(BASE_DIR, "assets", "data", "halodoclabelled.csv"),
    ]

    raw_path = find_first_existing(raw_candidates)
    lab_path = find_first_existing(labelled_candidates)

    # -------------------------
    # TABEL RAW
    # -------------------------
    st.subheader("📄 Tabel: Raw (asli)")
    if raw_path:
        st.markdown(f"**File ditemukan:** `{raw_path}`")
        try:
            raw_df = pd.read_csv(raw_path)
        except Exception as e:
            st.error(f"Gagal membaca file raw: {e}")
            raw_df = None

        if raw_df is not None:
            st.markdown(f"- Rows: **{raw_df.shape[0]:,}**, Columns: **{raw_df.shape[1]:,}**")
            # tampilkan preview
            st.dataframe(raw_df.head(100), use_container_width=True)

            with st.expander("Ringkasan singkat (Raw)"):
                st.write("Kolom:", list(raw_df.columns))
                st.write("Missing per kolom:")
                st.write(raw_df.isna().sum())
                # jika ada kolom rating/label
                for candidate in ["label", "rating", "sentiment", "label_raw"]:
                    if candidate in raw_df.columns:
                        st.write(f"Distribusi `{candidate}`:")
                        vc = raw_df[candidate].value_counts(dropna=False)
                        st.bar_chart(vc)
                        break
    else:
        st.info("File dataset raw tidak ditemukan. Pastikan `halodocreview.csv` berada di folder `data/` atau di root project.")

    # -------------------------
    # TABEL LABELLED
    # -------------------------
    st.subheader("🏷️ Tabel: Labelled (hasil preprocessing / berlabel)")
    if lab_path:
        st.markdown(f"**File ditemukan:** `{lab_path}`")
        try:
            lab_df = pd.read_csv(lab_path)
        except Exception as e:
            st.error(f"Gagal membaca file labelled: {e}")
            lab_df = None

        if lab_df is not None:
            st.markdown(f"- Rows: **{lab_df.shape[0]:,}**, Columns: **{lab_df.shape[1]:,}**")
            st.dataframe(lab_df.head(100), use_container_width=True)

            with st.expander("Ringkasan singkat (Labelled)"):
                st.write("Kolom:", list(lab_df.columns))
                st.write("Missing per kolom:")
                st.write(lab_df.isna().sum())

                # Distribusi label (jika ada kolom label)
                label_col = None
                for candidate in ["label", "sentiment", "y", "label_from_rating"]:
                    if candidate in lab_df.columns:
                        label_col = candidate
                        break
                if label_col:
                    st.write(f"Distribusi `{label_col}`:")
                    vc = lab_df[label_col].value_counts().sort_index()
                    st.bar_chart(vc)
                    st.write("Keterangan label: biasanya 0 = negatif, 1 = netral, 2 = positif (cek definisi preprocessing).")
                else:
                    st.info("Kolom label tidak ditemukan di file labelled. Pastikan pipeline preprocessing menambahkan kolom `label`.")

    else:
        st.info("File labelled tidak ditemukan. Setelah preprocessing, file output biasanya bernama `halodoclabelled.csv` atau `halodocclean.csv`.")

    # -------------------------
    # HASIL AKURASI & VISUALISASI EVALUASI
    # -------------------------
    st.subheader("📈 Hasil Akurasi & Visualisasi Evaluasi (PAC vs ComplementNB)")
    st.markdown("Berikut adalah gambaran hasil evaluasi yang mudah dipahami: akurasi tiap model, dan visualisasi yang umum (confusion matrix, per-class report).")

    eval_dir = os.path.join(BASE_DIR, "assets", "docs", "eval")
    shown_any = False
    if os.path.exists(eval_dir):
        eval_imgs = [f for f in os.listdir(eval_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if eval_imgs:
            shown_any = True
            cols = st.columns(2)
            for i, im in enumerate(eval_imgs):
                with cols[i % 2]:
                    st.image(os.path.join(eval_dir, im), caption=im, use_column_width=True)

    # coba baca metrics.json atau metrics.csv jika ada
    metrics_json = os.path.join(eval_dir, "metrics.json")
    metrics_csv = os.path.join(eval_dir, "metrics.csv")
    metrics_shown = False
    if os.path.exists(metrics_json):
        try:
            with open(metrics_json, "r", encoding="utf-8") as fh:
                metrics = json.load(fh)
            st.markdown("### Ringkasan metrik (dari `metrics.json`)")
            st.json(metrics)
            metrics_shown = True
        except Exception as e:
            st.warning(f"Gagal membaca metrics.json: {e}")
    elif os.path.exists(metrics_csv):
        try:
            dfm = pd.read_csv(metrics_csv)
            st.markdown("### Ringkasan metrik (dari `metrics.csv`)")
            st.dataframe(dfm, use_container_width=True)
            metrics_shown = True
        except Exception as e:
            st.warning(f"Gagal membaca metrics.csv: {e}")

    if not shown_any and not metrics_shown:
        st.info("Tidak menemukan gambar evaluasi atau file metrik. Untuk menampilkan hasil akurasi, letakkan gambar/hasil (mis. confusion_matrix.png, metrics.json) di folder `assets/docs/eval`.")

    # -------------------------
    # Penjelasan user-friendly
    # -------------------------
    st.subheader("📝 Penjelasan Hasil")
    st.markdown("""
    - **Tabel Raw**: berisi ulasan asli yang dikumpulkan dari Google Play. Gunakan ini untuk memeriksa sample data, pola bahasa, atau masalah kualitas data.
    - **Tabel Labelled**: berisi hasil preprocessing dan label sentimen yang dipakai model. Periksa distribusi label (apakah dataset seimbang?).
    - **Hasil Akurasi**: biasanya berisi metrik seperti *accuracy*, *precision*, *recall*, *F1-score* untuk tiap model. 
      - Jika ada dua model (PAC dan ComplementNB), bandingkan akurasi dan lihat per-class performa — satu model mungkin lebih baik menebak kelas positif, sementara yang lain lebih baik pada kelas negatif.
    - **Visualisasi**: confusion matrix membantu melihat kelas mana yang sering tertukar; distribusi label membantu melihat apakah model mungkin bias karena data yang tidak seimbang.
    """)

    st.markdown("Jika kamu mau, saya bisa tambahkan tombol `Download CSV` untuk masing-masing tabel atau export ringkasan metrik ke PDF/CSV.")

# ---- FOOTER ----
st.markdown("---")
st.caption("edited by = izzaaa")
st.caption("Referensi notebook: notebooks/halodoc.ipynb")