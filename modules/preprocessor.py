import json
import re
from pathlib import Path

import nltk
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Kolom teks yang umum dipakai tweet-harvest & export CSV lain
TEXT_COLUMN_CANDIDATES = (
    "full_text",
    "text",
    "tweet",
    "content",
    "body",
    "message",
    "tweet_text",
    "status",
    "description",
    "cleaned_text",
)

# Unduh data NLTK yang diperlukan
for resource in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Bersihkan nama kolom (BOM, spasi, kutip)."""
    df = df.copy()
    df.columns = [
        str(col).strip().strip('"').strip("'").replace("\ufeff", "").lower()
        for col in df.columns
    ]
    return df


def detect_text_column(df: pd.DataFrame, preferred: str = "full_text") -> str:
    """Temukan kolom teks tweet di DataFrame."""
    df = normalize_dataframe_columns(df)
    preferred = preferred.lower()

    if preferred in df.columns:
        return preferred

    for col in TEXT_COLUMN_CANDIDATES:
        if col in df.columns:
            return col

    # Heuristik: kolom string dengan rata-rata panjang teks terpanjang
    best_col = None
    best_avg = 0.0
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            avg_len = df[col].astype(str).str.len().mean()
            if avg_len > best_avg:
                best_avg = avg_len
                best_col = col

    if best_col and best_avg >= 10:
        return best_col

    available = ", ".join(df.columns.tolist()) or "(tidak ada kolom)"
    raise ValueError(
        f"Kolom teks tweet tidak ditemukan. "
        f"Pastikan CSV memiliki kolom seperti full_text atau text. "
        f"Kolom tersedia: {available}"
    )


class TextPreprocessor:
    """Kelas untuk membersihkan dan memproses teks tweet bahasa Indonesia."""

    def __init__(self, slang_path: str = "config/slang_dict.json", stopwords_path: str = "assets/stopwords_id.txt"):
        base_dir = Path(__file__).parent.parent
        slang_file = base_dir / slang_path
        stopwords_file = base_dir / stopwords_path

        with open(slang_file, "r", encoding="utf-8") as f:
            self.slang_dict = json.load(f)

        self.stemmer = StemmerFactory().create_stemmer()
        sastrawi_stopwords = set(StopWordRemoverFactory().get_stop_words())

        try:
            nltk_stopwords = set(nltk.corpus.stopwords.words("indonesian"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            nltk_stopwords = set(nltk.corpus.stopwords.words("indonesian"))

        custom_stopwords: set[str] = set()
        if stopwords_file.exists():
            with open(stopwords_file, "r", encoding="utf-8") as f:
                custom_stopwords = {line.strip().lower() for line in f if line.strip()}

        self.stopwords = sastrawi_stopwords | nltk_stopwords | custom_stopwords

    def clean_text(self, text: str) -> str:
        """Pipeline pembersihan teks tweet."""
        if not isinstance(text, str) or not text.strip():
            return ""

        text = text.lower()
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"https?://\S+|www\.\S+", "", text)
        text = re.sub(r"#(\w+)", r"\1", text)
        text = text.replace("$", "")
        text = re.sub(r"\d+", "", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\brt\b", "", text)
        text = re.sub(r"\s+", " ", text).strip()

        tokens = text.split()
        tokens = [self.slang_dict.get(token, token) for token in tokens]
        tokens = [token for token in tokens if token and token not in self.stopwords]
        tokens = [self.stemmer.stem(token) for token in tokens if len(token) > 1]

        return " ".join(tokens)

    def preprocess_dataframe(self, df: pd.DataFrame, text_col: str = "full_text") -> pd.DataFrame:
        """Terapkan preprocessing ke seluruh DataFrame."""
        df = normalize_dataframe_columns(df)
        text_col = detect_text_column(df, preferred=text_col)

        df["cleaned_text"] = df[text_col].astype(str).apply(self.clean_text)
        df["text_length"] = df[text_col].astype(str).apply(len)
        df["word_count"] = df["cleaned_text"].apply(lambda x: len(x.split()) if x else 0)
        if "full_text" not in df.columns and text_col != "full_text":
            df["full_text"] = df[text_col]
        return df
