import pandas as pd

POSITIVE_WORDS = [
    "bagus", "baik", "hebat", "luar biasa", "mantap", "keren", "setuju",
    "mendukung", "benar", "tepat", "profesional", "adil", "jujur", "transparan",
    "melindungi", "mengamankan", "membantu", "berhasil", "sukses", "berprestasi",
    "meningkat", "maju", "berkembang", "inovatif", "kreatif", "produktif",
    "positif", "optimis", "bahagia", "senang", "gembira", "bangga", "puas",
    "terima kasih", "terimakasih", "syukur", "berkah", "mulia", "terpuji",
    "terhormat", "terpercaya", "handal", "andal", "kompeten", "berkualitas",
    "efektif", "efisien", "cepat", "tepat waktu", "ramah", "sopan", "hormat",
    "peduli", "empati", "solidaritas", "kerjasama", "kolaborasi", "harmonis",
    "damai", "stabil", "aman", "nyaman", "sehat", "sejahtera", "makmur",
    "progresif", "modern", "cerdas", "pintar", "bijak", "berani", "tegas",
    "bertanggung jawab", "integritas", "dedikasi", "loyal", "setia", "percaya",
    "menang", "unggul", "terbaik", "hebatnya", "luarbiasa", "mantul", "top",
    "keren banget", "oke", "ok", "sip", "mantul", "juara", "heboh positif",
    "memuaskan", "menyenangkan", "menginspirasi", "memotivasi", "bermanfaat",
    "berharga", "berkah", "berlimpah", "berkembang pesat", "terobosan",
]

NEGATIVE_WORDS = [
    "buruk", "jelek", "gagal", "salah", "bohong", "tipu", "korupsi",
    "curang", "tidak adil", "merugikan", "merusak", "membahayakan", "ancaman",
    "kekerasan", "brutal", "represif", "sewenang-wenang", "diskriminasi",
    "intimidasi", "memeras", "mencuri", "merampok", "melanggar",
    "negatif", "pessimis", "sedih", "kecewa", "marah", "kesal", "jengkel",
    "frustasi", "putus asa", "menderita", "sengsara", "menyedihkan", "menyakitkan",
    "menakutkan", "mengerikan", "mencekam", "genting", "kritis", "parah",
    "fatal", "hancur", "rusak", "bobrok", "bangkrut", "kolaps", "krisis",
    "skandal", "penipuan", "penggelapan", "suap", "gratifikasi", "nepotisme",
    "kolusi", "monopoli", "penindasan", "penyiksaan", "pelecehan", "pembunuhan",
    "terorisme", "radikalisme", "ekstremisme", "hoax", "fitnah", "provokasi",
    "provokatif", "menyesatkan", "menipu", "memalsukan", "manipulasi", "rekayasa",
    "kebohongan", "dust", "palsu", "ilegal", "melawan hukum", "kriminal",
    "penjahat", "bandit", "maling", "pencuri", "koruptor", "terdakwa", "tersangka",
    "terbukti bersalah", "vonis", "hukuman", "pidana", "penjara", "denda",
    "protes", "demo", "unjuk rasa", "kerusuhan", "anarkis", "chaos", "kacau",
    "berantakan", "kotor", "kumuh", "miskin", "kemiskinan", "pengangguran",
    "inflasi", "mahal", "boros", "rugi", "kerugian", "bangkrut", "defisit",
    "korup", "busuk", "busuknya", "parasit", "vampir", "zalim", "kejam",
    "biadab", "tidak bertanggung jawab", "lalai", "ceroboh", "bodoh", "goblok",
    "tolol", "dungu", "bebal", "lemah", "payah", "jeblok", "jebloknya",
]

EMOTION_LEXICON = {
    "Senang": [
        "senang", "bahagia", "gembira", "suka", "cinta", "bangga", "terima kasih",
        "syukur", "puas", "mantap", "keren", "hebat", "juara", "menang", "berhasil",
        "lucu", "ngakak", "tertawa", "asyik", "seru", "wow", "amazing",
    ],
    "Sedih": [
        "sedih", "duka", "menangis", "kecewa", "pilu", "berduka", "nestapa",
        "merana", "terpuruk", "putus asa", "menyedihkan", "pilu", "perih",
        "sakit hati", "terluka", "kehilangan", "menyesal",
    ],
    "Marah": [
        "marah", "kesal", "jengkel", "geram", "murka", "ngamuk", "emosi",
        "benci", "dendam", "protes", "kecewa berat", "tidak terima", "mogok",
        "boikot", "tuntut", "demo", "unjuk rasa",
    ],
}

EMOTION_LABELS = ("Senang", "Sedih", "Marah")

_bert_pipeline_cache = None


def indobert_available() -> tuple[bool, str]:
    """Cek apakah dependensi IndoBERT (torch, torchvision, transformers) tersedia."""
    missing = []
    for package in ("torch", "torchvision", "transformers"):
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    if missing:
        return False, (
            f"Paket belum terinstal: {', '.join(missing)}. "
            "Jalankan: pip install torch torchvision transformers"
        )
    return True, ""


def load_bert_model():
    """Muat model IndoBERT untuk klasifikasi sentimen (lazy, tanpa Streamlit cache)."""
    global _bert_pipeline_cache
    if _bert_pipeline_cache is not None:
        return _bert_pipeline_cache

    ok, message = indobert_available()
    if not ok:
        raise RuntimeError(message)

    from transformers import pipeline

    _bert_pipeline_cache = pipeline(
        "sentiment-analysis",
        model="mdhugol/indonesia-bert-sentiment-classifier",
        tokenizer="mdhugol/indonesia-bert-sentiment-classifier",
    )
    return _bert_pipeline_cache


class SentimentAnalyzer:
    """Kelas analisis sentimen dan emosi dengan mode rule-based dan IndoBERT."""

    SENTIMENT_THRESHOLD = 1
    LABEL_MAP_BERT = {
        "LABEL_0": "Negatif",
        "LABEL_1": "Negatif",
        "LABEL_2": "Positif",
        "negative": "Negatif",
        "neutral": "Negatif",
        "positive": "Positif",
    }

    def __init__(self):
        self.positive_words = set(POSITIVE_WORDS)
        self.negative_words = set(NEGATIVE_WORDS)
        self.emotion_lexicon = EMOTION_LEXICON
        self._bert_pipeline = None
        self._bert_load_failed = False

    def _sentiment_from_emotion(self, emotion: str) -> str:
        """Petakan emosi ke sentimen biner (tanpa Netral)."""
        if emotion == "Senang":
            return "Positif"
        return "Negatif"

    def _emotion_from_sentiment(self, sentiment: str) -> str:
        """Fallback emosi jika tidak ada kata kunci emosi."""
        return "Senang" if sentiment == "Positif" else "Marah"

    def _load_bert(self):
        if self._bert_load_failed:
            raise RuntimeError("IndoBERT gagal dimuat sebelumnya, menggunakan rule-based.")
        if self._bert_pipeline is None:
            self._bert_pipeline = load_bert_model()
        return self._bert_pipeline

    def analyze_sentiment_rule_based(self, text: str, emotion_hint: str | None = None) -> dict:
        """Analisis sentimen berbasis kamus kata (hanya Positif/Negatif)."""
        if not text or not str(text).strip():
            label = self._sentiment_from_emotion(emotion_hint or "Marah")
            return {
                "label": label,
                "score": 0.0,
                "positive_count": 0,
                "negative_count": 0,
            }

        words = str(text).split()
        positive_count = sum(1 for w in words if w in self.positive_words)
        negative_count = sum(1 for w in words if w in self.negative_words)

        for phrase in self.positive_words:
            if " " in phrase and phrase in str(text):
                positive_count += 1
        for phrase in self.negative_words:
            if " " in phrase and phrase in str(text):
                negative_count += 1

        diff = positive_count - negative_count
        total = positive_count + negative_count

        if diff > 0:
            label = "Positif"
            score = diff / max(total, 1)
        elif diff < 0:
            label = "Negatif"
            score = abs(diff) / max(total, 1)
        else:
            label = self._sentiment_from_emotion(emotion_hint or "Marah")
            score = 0.0

        return {
            "label": label,
            "score": round(score, 4),
            "positive_count": positive_count,
            "negative_count": negative_count,
        }

    def analyze_emotion_rule_based(self, text: str) -> dict:
        """Analisis emosi: Senang, Sedih, atau Marah."""
        if not text or not str(text).strip():
            return {"label": "Marah", "score": 0.0}

        text_str = str(text)
        scores = {
            emotion: sum(1 for w in words if w in text_str)
            for emotion, words in self.emotion_lexicon.items()
        }

        max_emotion = max(scores, key=scores.get)
        max_score = scores[max_emotion]

        if max_score == 0:
            return {"label": "Marah", "score": 0.0}

        total = sum(scores.values())
        return {
            "label": max_emotion,
            "score": round(max_score / max(total, 1), 4),
        }

    def analyze_sentiment_bert(self, text: str, emotion_hint: str | None = None) -> dict:
        """Analisis sentimen menggunakan IndoBERT (tanpa kategori Netral)."""
        try:
            pipeline_model = self._load_bert()
            result = pipeline_model(str(text)[:512])[0]
            raw_label = result.get("label", "negative")
            label = self.LABEL_MAP_BERT.get(raw_label, raw_label)
            if label not in ("Positif", "Negatif"):
                label = self._sentiment_from_emotion(emotion_hint or "Marah")
            return {
                "label": label,
                "score": round(float(result.get("score", 0.0)), 4),
                "positive_count": 0,
                "negative_count": 0,
            }
        except Exception:
            self._bert_load_failed = True
            return self.analyze_sentiment_rule_based(text, emotion_hint=emotion_hint)

    def analyze_text(self, text: str, use_bert: bool = False) -> tuple[dict, dict]:
        """Analisis sentimen dan emosi untuk satu teks."""
        emo = self.analyze_emotion_rule_based(text)
        if emo["score"] == 0.0:
            if use_bert and not self._bert_load_failed:
                try:
                    sent_preview = self.analyze_sentiment_bert(text)
                    emo = {
                        "label": self._emotion_from_sentiment(sent_preview["label"]),
                        "score": 0.0,
                    }
                except Exception:
                    pass

        if use_bert and not self._bert_load_failed:
            sent = self.analyze_sentiment_bert(text, emotion_hint=emo["label"])
        else:
            sent = self.analyze_sentiment_rule_based(text, emotion_hint=emo["label"])

        if emo["score"] == 0.0:
            emo = {
                "label": self._emotion_from_sentiment(sent["label"]),
                "score": 0.0,
            }

        return sent, emo

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "cleaned_text",
        use_bert: bool = False,
    ) -> pd.DataFrame:
        """Terapkan analisis sentimen dan emosi ke seluruh DataFrame."""
        import streamlit as st

        if use_bert:
            ok, message = indobert_available()
            if not ok:
                st.warning(f"⚠️ IndoBERT tidak tersedia. {message}")
                st.info("Menggunakan analisis rule-based sebagai fallback.")
                use_bert = False

        df = df.copy()
        total = len(df)

        sentiments = []
        sentiment_scores = []
        emotions = []
        emotion_scores = []

        progress_bar = st.progress(0, text="Menganalisis sentimen dan emosi...")
        bert_warning_shown = False

        for idx, text in enumerate(df[text_col].fillna("")):
            if use_bert and not self._bert_load_failed:
                sent, emo = self.analyze_text(text, use_bert=True)
                if self._bert_load_failed and not bert_warning_shown:
                    st.warning("⚠️ IndoBERT gagal dimuat. Beralih ke rule-based.")
                    bert_warning_shown = True
                    sent, emo = self.analyze_text(text, use_bert=False)
            else:
                sent, emo = self.analyze_text(text, use_bert=False)

            sentiments.append(sent["label"])
            sentiment_scores.append(sent["score"])
            emotions.append(emo["label"])
            emotion_scores.append(emo["score"])

            if total > 0:
                progress_bar.progress((idx + 1) / total)

        progress_bar.empty()

        df["sentiment"] = sentiments
        df["sentiment_score"] = sentiment_scores
        df["emotion"] = emotions
        df["emotion_score"] = emotion_scores
        return df
