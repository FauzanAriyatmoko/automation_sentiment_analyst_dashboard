"""
Modul visualisasi dashboard analisis sentimen Twitter/X.
"""

from collections import Counter
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud

SENTIMENT_COLORS = {
    "Positif": "#2ECC40",
    "Negatif": "#FF4136",
}

EMOTION_COLORS = {
    "Senang": "#FFD700",
    "Sedih": "#4169E1",
    "Marah": "#FF4136",
}

EMOTION_LABELS = ("Senang", "Sedih", "Marah")


class DashboardVisualizer:
    """Kelas untuk membuat chart dan word cloud interaktif."""

    def plot_sentiment_distribution(self, df: pd.DataFrame) -> go.Figure:
        """Pie chart distribusi sentimen."""
        counts = df["sentiment"].value_counts().reset_index()
        counts.columns = ["sentiment", "count"]

        fig = px.pie(
            counts,
            names="sentiment",
            values="count",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Distribusi Sentimen Tweet",
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(
            template="plotly_white",
            font=dict(color="#14171A"),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        return fig

    def plot_sentiment_bar(self, df: pd.DataFrame) -> go.Figure:
        """Bar chart distribusi sentimen."""
        counts = df["sentiment"].value_counts().reset_index()
        counts.columns = ["sentiment", "count"]

        fig = px.bar(
            counts,
            x="sentiment",
            y="count",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Distribusi Sentimen (Bar Chart)",
            text="count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            xaxis_title="Sentimen",
            yaxis_title="Jumlah Tweet",
        )
        return fig

    def plot_emotion_distribution(self, df: pd.DataFrame) -> go.Figure:
        """Bar chart horizontal distribusi emosi (Senang, Sedih, Marah)."""
        counts = (
            df[df["emotion"].isin(EMOTION_LABELS)]["emotion"]
            .value_counts()
            .reindex(EMOTION_LABELS, fill_value=0)
            .reset_index()
        )
        counts.columns = ["emotion", "count"]
        counts = counts.sort_values("count", ascending=True)

        fig = px.bar(
            counts,
            x="count",
            y="emotion",
            orientation="h",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            title="Distribusi Emosi Tweet",
            text="count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            xaxis_title="Jumlah Tweet",
            yaxis_title="Emosi",
        )
        return fig

    def plot_sentiment_timeline(self, df: pd.DataFrame) -> go.Figure:
        """Line chart sentimen per hari."""
        if "created_at" not in df.columns:
            fig = go.Figure()
            fig.add_annotation(
                text="Kolom created_at tidak tersedia",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )
            return fig

        timeline_df = df.copy()
        timeline_df["date"] = pd.to_datetime(timeline_df["created_at"], errors="coerce")
        timeline_df = timeline_df.dropna(subset=["date"])
        timeline_df["date"] = timeline_df["date"].dt.date

        daily = (
            timeline_df.groupby(["date", "sentiment"])
            .size()
            .reset_index(name="count")
        )

        fig = px.line(
            daily,
            x="date",
            y="count",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Timeline Sentimen per Hari",
            markers=True,
        )
        fig.update_layout(
            template="plotly_white",
            xaxis_title="Tanggal",
            yaxis_title="Jumlah Tweet",
        )
        return fig

    def plot_engagement_analysis(self, df: pd.DataFrame) -> go.Figure:
        """Scatter plot engagement vs sentimen."""
        like_col = next((c for c in ("like_count", "favorite_count", "likes") if c in df.columns), None)
        rt_col = next((c for c in ("retweet_count", "retweets") if c in df.columns), None)
        text_col = next((c for c in ("full_text", "text", "cleaned_text") if c in df.columns), "cleaned_text")

        if not like_col or not rt_col:
            fig = go.Figure()
            fig.add_annotation(
                text="Data engagement tidak tersedia",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )
            return fig

        plot_df = df.copy()
        plot_df[like_col] = pd.to_numeric(plot_df[like_col], errors="coerce").fillna(0)
        plot_df[rt_col] = pd.to_numeric(plot_df[rt_col], errors="coerce").fillna(0)
        plot_df["preview"] = plot_df[text_col].astype(str).str[:80] + "..."

        fig = px.scatter(
            plot_df,
            x=like_col,
            y=rt_col,
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            hover_data=["preview"],
            title="Analisis Engagement (Like vs Retweet)",
            opacity=0.7,
        )
        fig.update_layout(
            template="plotly_white",
            xaxis_title="Like Count",
            yaxis_title="Retweet Count",
        )
        return fig

    def plot_text_length_distribution(self, df: pd.DataFrame) -> go.Figure:
        """Histogram panjang teks sebelum dan sesudah preprocessing."""
        from plotly.subplots import make_subplots

        text_col = next((c for c in ("full_text", "text") if c in df.columns), None)
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Sebelum Preprocessing", "Sesudah Preprocessing"),
        )

        if text_col:
            before_lengths = df[text_col].astype(str).apply(len)
            fig.add_trace(
                go.Histogram(x=before_lengths, name="Sebelum", marker_color="#1DA1F2"),
                row=1, col=1,
            )

        after_lengths = df.get("word_count", df.get("text_length", pd.Series([0])))
        fig.add_trace(
            go.Histogram(x=after_lengths, name="Sesudah", marker_color="#2ECC40"),
            row=1, col=2,
        )

        fig.update_layout(
            template="plotly_white",
            title_text="Distribusi Panjang Teks",
            showlegend=False,
            barmode="overlay",
        )
        return fig

    def generate_wordcloud(
        self,
        df: pd.DataFrame,
        sentiment_filter: str = "all",
    ) -> plt.Figure:
        """Generate word cloud berdasarkan filter sentimen."""
        filtered = df.copy()
        if sentiment_filter == "Positif":
            filtered = filtered[filtered["sentiment"] == "Positif"]
            colormap = "Greens"
        elif sentiment_filter == "Negatif":
            filtered = filtered[filtered["sentiment"] == "Negatif"]
            colormap = "Reds"
        else:
            colormap = "viridis"

        text = " ".join(filtered["cleaned_text"].dropna().astype(str))
        if not text.strip():
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.text(0.5, 0.5, "Tidak ada data untuk word cloud", ha="center", va="center")
            ax.axis("off")
            return fig

        wc = WordCloud(
            width=800,
            height=400,
            background_color="white",
            colormap=colormap,
            max_words=200,
            collocations=False,
        ).generate(text)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Word Cloud — {sentiment_filter}")
        return fig

    def plot_word_frequency(self, df: pd.DataFrame, top_n: int = 20) -> go.Figure:
        """Bar chart frekuensi kata paling umum."""
        words = " ".join(df["cleaned_text"].dropna().astype(str)).split()
        counter = Counter(words).most_common(top_n)
        if not counter:
            return go.Figure()

        freq_df = pd.DataFrame(counter, columns=["word", "count"])
        fig = px.bar(
            freq_df,
            x="count",
            y="word",
            orientation="h",
            title=f"Top {top_n} Kata Paling Sering Muncul",
            color="count",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            template="plotly_white",
            yaxis=dict(categoryorder="total ascending"),
            showlegend=False,
        )
        return fig

    def plot_bigram_frequency(self, df: pd.DataFrame, top_n: int = 15) -> go.Figure:
        """Bar chart bigram paling umum."""
        bigrams = []
        for text in df["cleaned_text"].dropna().astype(str):
            tokens = text.split()
            bigrams.extend(zip(tokens, tokens[1:]))

        counter = Counter([" ".join(bg) for bg in bigrams]).most_common(top_n)
        if not counter:
            return go.Figure()

        bigram_df = pd.DataFrame(counter, columns=["bigram", "count"])
        fig = px.bar(
            bigram_df,
            x="count",
            y="bigram",
            orientation="h",
            title=f"Top {top_n} Bigram Paling Umum",
            color="count",
            color_continuous_scale="Viridis",
        )
        fig.update_layout(
            template="plotly_white",
            yaxis=dict(categoryorder="total ascending"),
            showlegend=False,
        )
        return fig

    def get_top_words_by_sentiment(self, df: pd.DataFrame, sentiment: str, top_n: int = 10) -> List[tuple]:
        """Ambil kata-kata teratas berdasarkan sentimen."""
        subset = df[df["sentiment"] == sentiment]
        words = " ".join(subset["cleaned_text"].dropna().astype(str)).split()
        return Counter(words).most_common(top_n)

    def create_summary_metrics(self, df: pd.DataFrame) -> dict:
        """Hitung metrik ringkasan dashboard."""
        total = len(df)
        sentiment_counts = df["sentiment"].value_counts()
        positive_count = int(sentiment_counts.get("Positif", 0))
        negative_count = int(sentiment_counts.get("Negatif", 0))

        emotion_counts = df["emotion"].value_counts()
        senang_count = int(emotion_counts.get("Senang", 0))
        sedih_count = int(emotion_counts.get("Sedih", 0))
        marah_count = int(emotion_counts.get("Marah", 0))

        like_col = next((c for c in ("like_count", "favorite_count", "likes") if c in df.columns), None)
        rt_col = next((c for c in ("retweet_count", "retweets") if c in df.columns), None)

        avg_likes = float(pd.to_numeric(df[like_col], errors="coerce").mean()) if like_col else 0.0
        avg_retweets = float(pd.to_numeric(df[rt_col], errors="coerce").mean()) if rt_col else 0.0

        most_common_emotion = (
            df[df["emotion"].isin(EMOTION_LABELS)]["emotion"].mode().iloc[0]
            if "emotion" in df.columns and not df.empty
            else "Marah"
        )

        words = " ".join(df["cleaned_text"].dropna().astype(str)).split()
        top_keywords = [w for w, _ in Counter(words).most_common(10)]

        return {
            "total_tweets": total,
            "positive_count": positive_count,
            "positive_pct": round(positive_count / total * 100, 1) if total else 0.0,
            "negative_count": negative_count,
            "negative_pct": round(negative_count / total * 100, 1) if total else 0.0,
            "senang_count": senang_count,
            "senang_pct": round(senang_count / total * 100, 1) if total else 0.0,
            "sedih_count": sedih_count,
            "sedih_pct": round(sedih_count / total * 100, 1) if total else 0.0,
            "marah_count": marah_count,
            "marah_pct": round(marah_count / total * 100, 1) if total else 0.0,
            "avg_likes": round(avg_likes, 1),
            "avg_retweets": round(avg_retweets, 1),
            "most_common_emotion": most_common_emotion,
            "top_keywords": top_keywords,
        }
