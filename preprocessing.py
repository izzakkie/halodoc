"""
preprocessing.py

Fungsi utama:
- run_preprocessing(...): jalankan pipeline cleaning + labeling, simpan CSV cleaned + labeled.
- execute_notebook(nb_path): (opsional) coba eksekusi notebook preprocessing (memerlukan nbformat + nbconvert).

Usage:
- Import dan panggil run_preprocessing dari Streamlit app atau skrip lain.
"""

import os
import re
import html
import json
from pathlib import Path
from collections import Counter
import pandas as pd

# Optional deps
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    _has_sastrawi = True
except Exception:
    _has_sastrawi = False

try:
    import emoji
    _has_emoji = True
except Exception:
    _has_emoji = False

# ---------- Basic resources ----------
DEFAULT_SLANG = {
    "gpp": "tidak apa apa", "gak": "tidak", "ga": "tidak", "tdk": "tidak",
    "td": "tidak", "krn": "karena", "mksh": "terima kasih", "makasih": "terima kasih",
    "thx": "terima kasih", "sis": "sister", "brb": "segera kembali", "omg": "astaga"
    # tambahkan sesuai kebutuhan
}

NEGATIONS = {"tidak", "gak", "ga", "nggak", "bukan", "tdk"}

# ---------- Utilities ----------
def _load_stopwords():
    if _has_sastrawi:
        try:
            factory = StopWordRemoverFactory()
            sw = set(factory.get_stop_words())
            return sw
        except Exception:
            return set()
    return set()

_stopwords = _load_stopwords()

if _has_sastrawi:
    _stemmer = StemmerFactory().create_stemmer()
else:
    _stemmer = None

def _replace_slang(text, slang_dict):
    if not slang_dict:
        return text
    pattern = r'\b(' + '|'.join(re.escape(k) for k in slang_dict.keys()) + r')\b'
    def repl(m):
        return slang_dict.get(m.group(0), m.group(0))
    return re.sub(pattern, repl, text)

def _emoji_to_token(text):
    # Jika lib emoji tidak tersedia, lewati (biarkan karakter emoji tetap ada)
    if not _has_emoji:
        return text
    out = []
    for ch in text:
        if ch in emoji.EMOJI_DATA:
            name = emoji.EMOJI_DATA[ch].get('en', '')
            # sederhana: map kata kunci ke token
            if any(k in name for k in ('smile','grin','happy','joy','heart','love')):
                out.append('EMO_POS')
            elif any(k in name for k in ('sad','cry','angry','frown','disappointed','tear')):
                out.append('EMO_NEG')
            else:
                out.append('EMO_NEU')
        else:
            out.append(ch)
    return ''.join(out)

def _clean_text(text, slang_dict=None, remove_urls=True, keep_emoji_tokens=True,
                collapse_repeats=True, lower=True):
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if s == "":
        return ""
    s = html.unescape(s)
    if lower:
        s = s.lower()
    # emoji -> token
    if keep_emoji_tokens:
        s = _emoji_to_token(s)
    # expand slang BEFORE stripping punctuation
    if slang_dict:
        s = _replace_slang(s, slang_dict)
    if remove_urls:
        s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'@\w+|#\w+', ' ', s)
    # keep EMO_* tokens, remove other punctuation
    # temporarily protect EMO_ tokens
    s = s.replace('EMO_POS', ' EMO_POS ').replace('EMO_NEG', ' EMO_NEG ').replace('EMO_NEU', ' EMO_NEU ')
    s = re.sub(r'[^\w\s]', ' ', s)
    if collapse_repeats:
        # collapse excessive repeated characters: e.g. loooove -> loove
        s = re.sub(r'(\w)\1{2,}', r'\1\1', s)
    # normalize whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def _tokenize_and_process(s, do_stopword=True, do_stem=True, min_tokens=1):
    if not isinstance(s, str) or s == "":
        return ""
    tokens = [t for t in s.split() if t]
    # preserve negation tokens by not removing them when removing stopwords
    if do_stopword and _stopwords:
        tokens = [t for t in tokens if (t not in _stopwords) or (t in NEGATIONS or t.startswith('EMO_'))]
    if do_stem and _stemmer:
        tokens = [_stemmer.stem(t) for t in tokens]
    if len(tokens) < min_tokens:
        return ""
    return " ".join(tokens)

# ---------- Labeling helper ----------
def label_from_rating(score, mapping='3way'):
    """
    mapping: '3way' -> 0:neg (<=2), 1:neutral (==3), 2:pos (>=4)
             'binary' -> 0:neg (<=3), 1:pos (>=4)
    """
    try:
        s = float(score)
    except Exception:
        return None
    if mapping == '3way':
        if s <= 2:
            return 0
        elif s == 3:
            return 1
        else:
            return 2
    else:  # binary
        return 1 if s >= 4 else 0

# ---------- Main pipeline ----------
def run_preprocessing(
    input_csv,
    output_clean_csv=None,
    output_labeled_csv=None,
    slang_dict=None,
    do_stopword=True,
    do_stem=False,
    label_from_rating_flag=True,
    label_mapping='3way',
    text_col_candidates=('content','review','text','comment'),
    rating_col_candidates=('score','rating','ratings'),
    min_tokens=1,
    save_intermediate=True,
):
    """
    Run full preprocessing pipeline:
    - load CSV
    - clean text -> cleaned column 'cleaned'
    - optionally label from rating -> column 'label' (int)
    - saves cleaned CSV and labeled CSV if requested
    Returns dict: {'cleaned_csv': path or None, 'labeled_csv': path or None, 'stats': {...}}
    """
    slang_dict = slang_dict or DEFAULT_SLANG
    input_csv = Path(input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    # detect text column
    text_col = next((c for c in text_col_candidates if c in df.columns), None)
    if text_col is None:
        # try heuristics: longest text-like column
        text_col = None
        for c in df.columns:
            if df[c].dtype == object:
                # pick first object column as fallback
                text_col = c
                break
        if text_col is None:
            raise ValueError("Tidak menemukan kolom teks di CSV input. Kandidat: " + ", ".join(text_col_candidates))

    # detect rating column if needed
    rating_col = None
    if label_from_rating_flag:
        rating_col = next((c for c in rating_col_candidates if c in df.columns), None)
        # allow integer-like column named 'score' etc.
        # if not found, set label_from_rating_flag False
        if rating_col is None:
            label_from_rating_flag = False

    # keep raw text for audit
    df['raw_text_for_preproc'] = df[text_col].astype(str)

    # apply cleaning
    cleaned_list = []
    for raw in df['raw_text_for_preproc'].tolist():
        c1 = _clean_text(raw, slang_dict=slang_dict)
        c2 = _tokenize_and_process(c1, do_stopword=do_stopword, do_stem=do_stem, min_tokens=min_tokens)
        cleaned_list.append(c2)

    df['cleaned'] = cleaned_list

    # Stats about dropped items
    dropped_mask = df['cleaned'] == ""
    dropped_count = int(dropped_mask.sum())
    total = len(df)
    kept = total - dropped_count

    # Labeling
    if label_from_rating_flag and rating_col:
        df['label'] = df[rating_col].apply(lambda x: label_from_rating(x, mapping=label_mapping))
    else:
        df['label'] = None

    # If labeling via rating, count distribution
    label_counts = None
    if df['label'].notnull().any():
        label_counts = dict(Counter(df['label'].dropna().astype(int).tolist()))

    # Save outputs
    out_clean = None
    out_labeled = None
    if save_intermediate:
        if output_clean_csv is None:
            output_clean_csv = os.path.join(input_csv.parent, 'halodocclean.csv')
        if output_labeled_csv is None:
            output_labeled_csv = os.path.join(input_csv.parent, 'halodoclabelled.csv')

        # save cleaned rows (keep raw + cleaned + label if present). We keep all rows but allow empty cleaned.
        df.to_csv(output_clean_csv, index=False)
        out_clean = output_clean_csv

        # labeled: if labeling available, keep rows with label assigned
        if label_from_rating_flag and rating_col:
            df.to_csv(output_labeled_csv, index=False)
        else:
            # still write labeled CSV with label column (might be None)
            df.to_csv(output_labeled_csv, index=False)
        out_labeled = output_labeled_csv

    stats = {
        'total_rows': total,
        'kept_rows': kept,
        'dropped_rows': dropped_count,
        'label_counts': label_counts
    }

    return {
        'cleaned_csv': out_clean,
        'labeled_csv': out_labeled,
        'stats': stats
    }

# ---------- Optional: execute notebook (nbformat + nbconvert) ----------
def execute_notebook(nb_path, output_nb=None, timeout=600):
    """
    Attempt to execute a notebook and return path to executed notebook (output_nb).
    Requires: nbformat, nbconvert
    Returns output path or raises Exception.
    """
    try:
        import nbformat
        from nbconvert.preprocessors import ExecutePreprocessor
    except Exception as e:
        raise RuntimeError("nbformat/nbconvert tidak tersedia di environment. Install lewat pip: pip install nbformat nbconvert") from e

    nb_path = Path(nb_path)
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=timeout, kernel_name='python3')

    try:
        ep.preprocess(nb, {'metadata': {'path': str(nb_path.parent)}})
    except Exception as e:
        raise RuntimeError(f"Eksekusi notebook gagal: {e}") from e

    if output_nb is None:
        output_nb = str(nb_path.parent / (nb_path.stem + '_executed.ipynb'))
    with open(output_nb, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

    return output_nb

# If module executed directly for quick test
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input CSV path")
    p.add_argument("--out_clean", default=None)
    p.add_argument("--out_label", default=None)
    p.add_argument("--do_stem", action='store_true')
    p.add_argument("--do_stopword", action='store_true')
    p.add_argument("--label_from_rating", action='store_true')
    args = p.parse_args()

    res = run_preprocessing(
        input_csv=args.input,
        output_clean_csv=args.out_clean,
        output_labeled_csv=args.out_label,
        do_stopword=args.do_stopword,
        do_stem=args.do_stem,
        label_from_rating_flag=args.label_from_rating,
        label_mapping='3way'
    )
    print("Done. Results:", res)
