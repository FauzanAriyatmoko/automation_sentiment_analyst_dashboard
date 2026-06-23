import io
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from modules.crawler import TwitterCrawler, read_harvest_csv
from modules.preprocessor import TextPreprocessor, normalize_dataframe_columns
from modules.sentiment_analyzer import SentimentAnalyzer
from modules.visualizer import DashboardVisualizer

# ── Konfigurasi Halaman ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Automation Sentiment Analyst",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Kustom ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-header {
        color: #1DA1F2;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #657786;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        color: #1DA1F2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session State ──────────────────────────────────────────────────────────────
if "auth_token" not in st.session_state:
    st.session_state.auth_token = ""
if "crawled_data" not in st.session_state:
    st.session_state.crawled_data = None
if "analyzed_data" not in st.session_state:
    st.session_state.analyzed_data = None
if "crawling_status" not in st.session_state:
    st.session_state.crawling_status = "idle"
if "analysis_options" not in st.session_state:
    st.session_state.analysis_options = []


def create_dummy_data(n: int = 50) -> pd.DataFrame:
    """Buat data dummy untuk testing tanpa crawling."""
    import random

    positive_tweets = [
        "Pemerintah melakukan kerja bagus dalam menangani kasus ini. Transparan dan profesional!",
        "Hebat! Reformasi yang dilakukan sangat membantu rakyat. Setuju sepenuhnya.",
        "Keren banget inovasi teknologi pemerintah. Maju terus Indonesia!",
        "Terima kasih atas dedikasi dan integritas yang ditunjukkan. Bangga!",
        "Kebijakan ini adil dan berpihak pada rakyat kecil. Sukses selalu!",
    ]
    negative_tweets = [
        "Korupsi masih marak dan tidak ada tindakan tegas. Kecewa berat!",
        "Pemerintah gagal melindungi rakyat. Ini skandal besar yang merugikan!",
        "Penipuan dan manipulasi data terus terjadi. Marah sekali!",
        "Diskriminasi dan kekerasan masih terjadi. Represif dan sewenang-wenang!",
        "Krisis ekonomi makin parah, rakyat menderita. Protes terus!",
    ]
    sad_tweets = [
        "Sangat menyedihkan melihat kondisi rakyat yang semakin terpuruk.",
        "Duka mendalam atas musibah yang menimpa banyak keluarga.",
        "Kecewa dan pilu dengan kebijakan yang tidak berpihak pada rakyat.",
    ]

    rows = []
    base_date = datetime.now() - timedelta(days=30)
    for i in range(n):
        sentiment_group = random.choice(["pos", "neg", "sad"])
        if sentiment_group == "pos":
            text = random.choice(positive_tweets)
        elif sentiment_group == "sad":
            text = random.choice(sad_tweets)
        else:
            text = random.choice(negative_tweets)

        rows.append({
            "id": f"tweet_{i+1}",
            "full_text": text,
            "created_at": (base_date + timedelta(days=random.randint(0, 29))).isoformat(),
            "like_count": random.randint(0, 500),
            "retweet_count": random.randint(0, 200),
            "reply_count": random.randint(0, 50),
            "user_screen_name": f"user_{random.randint(1, 100)}",
        })

    return pd.DataFrame(rows)


def run_analysis_pipeline(df: pd.DataFrame, use_bert: bool = False) -> pd.DataFrame:
    """Jalankan preprocessing dan analisis sentimen."""
    df = normalize_dataframe_columns(df)
    if df.empty:
        raise ValueError("DataFrame kosong. Tidak ada tweet untuk dianalisis.")
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataframe(df)
    analyzer = SentimentAnalyzer()
    df = analyzer.analyze_dataframe(df, use_bert=use_bert)
    return df


def render_welcome():
    """Tampilkan halaman welcome jika belum ada data."""
    st.markdown('<p class="main-header">Dashboard Automation Sentiment Analyst</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Analisis sentimen dan emosi tweet Twitter/X secara otomatis</p>',
        unsafe_allow_html=True,
    )

    st.info(
        "👋 Selamat datang! Masukkan **Auth Token** Twitter/X di sidebar, "
        "konfigurasi crawling, lalu klik **Mulai Crawling & Analisis** — "
        "atau gunakan data dummy untuk demo."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1. Autentikasi**")
        st.caption("Masukkan auth_token dari cookies twitter.com")
    with col2:
        st.markdown("**2. Crawling**")
        st.caption("Pilih keyword atau thread URL untuk crawl tweet")
    with col3:
        st.markdown("**3. Analisis**")
        st.caption("Sentimen, emosi, word cloud, dan engagement otomatis")

    if st.button("🧪 Muat Data Dummy (Demo)", type="secondary"):
        with st.spinner("Memproses data dummy..."):
            df = create_dummy_data(50)
            df = run_analysis_pipeline(df, use_bert=False)
            st.session_state.analyzed_data = df
            st.session_state.crawling_status = "done"
        st.toast("Data dummy berhasil dimuat!", icon="🎉")
        st.rerun()


def render_overview_tab(df: pd.DataFrame, viz: DashboardVisualizer, metrics: dict):
    """Tab Overview — metrik dan chart utama."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tweet", metrics["total_tweets"])
    col2.metric("😊 Senang", f"{metrics['senang_pct']}%", f"{metrics['senang_count']} tweet")
    col3.metric("😢 Sedih", f"{metrics['sedih_pct']}%", f"{metrics['sedih_count']} tweet")
    col4.metric("😠 Marah", f"{metrics['marah_pct']}%", f"{metrics['marah_count']} tweet")

    st.plotly_chart(viz.plot_emotion_distribution(df), width="stretch", key="overview_emotion_dist")

    if "created_at" in df.columns:
        st.plotly_chart(viz.plot_sentiment_timeline(df), width="stretch", key="overview_sentiment_timeline")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Rata-rata Like", metrics["avg_likes"])
    col_b.metric("Rata-rata Retweet", metrics["avg_retweets"])
    col_c.metric("Emosi Dominan", metrics["most_common_emotion"])

    if metrics["top_keywords"]:
        st.markdown("**🔑 Top Keywords:** " + ", ".join(f"`{k}`" for k in metrics["top_keywords"][:10]))


def render_sentiment_tab(df: pd.DataFrame, viz: DashboardVisualizer):
    """Tab Sentimen — distribusi, engagement, dan tabel filter."""
    col_left, col_right = st.columns([0.6, 0.4])

    with col_left:
        st.plotly_chart(viz.plot_sentiment_bar(df), width="stretch", key="sentiment_bar")

    with col_right:
        st.markdown("**Top 10 Kata Positif**")
        pos_words = viz.get_top_words_by_sentiment(df, "Positif", 10)
        if pos_words:
            st.table(pd.DataFrame(pos_words, columns=["Kata", "Frekuensi"]))
        else:
            st.caption("Tidak ada data positif.")

        st.markdown("**Top 10 Kata Negatif**")
        neg_words = viz.get_top_words_by_sentiment(df, "Negatif", 10)
        if neg_words:
            st.table(pd.DataFrame(neg_words, columns=["Kata", "Frekuensi"]))
        else:
            st.caption("Tidak ada data negatif.")

    st.plotly_chart(viz.plot_engagement_analysis(df), width="stretch", key="sentiment_engagement")

    sentiment_filter = st.radio(
        "Filter berdasarkan sentimen:",
        ["Semua", "Positif", "Negatif"],
        horizontal=True,
    )

    filtered = df if sentiment_filter == "Semua" else df[df["sentiment"] == sentiment_filter]
    display_cols = [c for c in ("full_text", "sentiment", "sentiment_score", "like_count", "retweet_count") if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(100), width="stretch", hide_index=True)


def render_emotion_tab(df: pd.DataFrame, viz: DashboardVisualizer):
    """Tab Emosi — distribusi emosi dan sample tweet."""
    st.plotly_chart(viz.plot_emotion_distribution(df), width="stretch", key="emotion_dist")

    emotions_to_show = ["Marah", "Sedih", "Senang"]
    cols = st.columns(3)

    text_col = next((c for c in ("full_text", "text") if c in df.columns), "cleaned_text")

    for col, emotion in zip(cols, emotions_to_show):
        with col:
            st.markdown(f"**😊 Emosi {emotion}**")
            samples = df[df["emotion"] == emotion][text_col].head(5).tolist()
            if samples:
                for i, tweet in enumerate(samples, 1):
                    st.caption(f"{i}. {str(tweet)[:120]}...")
            else:
                st.caption(f"Tidak ada tweet dengan emosi {emotion}.")


def render_wordcloud_tab(df: pd.DataFrame, viz: DashboardVisualizer):
    """Tab Word Cloud — visualisasi kata dan frekuensi."""
    wc_filter = st.radio(
        "Tampilkan word cloud untuk:",
        ["Semua Tweet", "Hanya Positif", "Hanya Negatif"],
        horizontal=True,
    )
    filter_map = {"Semua Tweet": "all", "Hanya Positif": "Positif", "Hanya Negatif": "Negatif"}
    fig = viz.generate_wordcloud(df, sentiment_filter=filter_map[wc_filter])
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz.plot_word_frequency(df), width="stretch", key="wordcloud_freq")
    with col2:
        st.plotly_chart(viz.plot_bigram_frequency(df), width="stretch", key="wordcloud_bigram")


def render_raw_data_tab(df: pd.DataFrame):
    """Tab Data Mentah — tabel, filter, dan download."""
    search = st.text_input("🔍 Cari teks tweet:", placeholder="Ketik kata kunci...")
    all_cols = df.columns.tolist()
    default_cols = [c for c in ("full_text", "cleaned_text", "sentiment", "emotion", "like_count", "retweet_count", "created_at") if c in all_cols]
    selected_cols = st.multiselect("Kolom yang ditampilkan:", all_cols, default=default_cols or all_cols[:8])

    display_df = df.copy()
    text_col = next((c for c in ("full_text", "text", "cleaned_text") if c in display_df.columns), None)
    if search and text_col:
        display_df = display_df[display_df[text_col].astype(str).str.contains(search, case=False, na=False)]

    st.dataframe(display_df[selected_cols], width="stretch", hide_index=True)

    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False, sep=";")
    st.download_button(
        label="⬇️ Download CSV Hasil Analisis",
        data=csv_buffer.getvalue(),
        file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Konfigurasi")

    # SECTION 1: Autentikasi
    st.markdown("### 🔑 Autentikasi Twitter/X")
    auth_token_input = st.text_input(
        "🔑 Twitter/X Auth Token",
        type="password",
        value=st.session_state.auth_token,
        help="Token ini didapat dari cookies twitter.com (auth_token). "
             "Token disimpan hanya di session ini dan tidak disimpan ke server.",
    )
    if auth_token_input:
        st.session_state.auth_token = auth_token_input

    st.warning("⚠️ Auth token hanya aktif selama sesi ini dan tidak disimpan.")

    with st.expander("ℹ️ Cara mendapatkan Auth Token"):
        st.markdown(
            """
            1. Login ke **twitter.com** di browser
            2. Buka **Developer Tools** (F12)
            3. Pergi ke tab **Application** > **Cookies** > **twitter.com**
            4. Cari cookie bernama **`auth_token`**
            5. Salin nilainya dan paste di sini
            """
        )

    st.divider()

    # SECTION 2: Konfigurasi Crawling
    st.markdown("### 📡 Konfigurasi Crawling")
    crawl_mode = st.radio("Mode Crawling:", ["Keyword/Pencarian", "Thread URL"])

    keyword = ""
    thread_url = ""
    if crawl_mode == "Keyword/Pencarian":
        keyword = st.text_area(
            "Keyword Pencarian:",
            placeholder="Korupsi Pertamina lang:id until:2025-04-01 since:2025-02-14",
            height=80,
        )
        st.caption(
            "Gunakan operator Twitter Advanced Search: "
            "lang:id, until:YYYY-MM-DD, since:YYYY-MM-DD, min_replies:N, min_faves:N, min_retweets:N"
        )
    else:
        thread_url = st.text_input(
            "URL Thread Twitter/X:",
            placeholder="https://twitter.com/username/status/1234567890",
        )

    limit = st.number_input("Limit Tweet:", min_value=10, max_value=1000, value=100, step=10)
    filename = st.text_input("Nama File Output (tanpa ekstensi):", value="hasil_crawling")

    st.divider()

    # SECTION 3: Konfigurasi Analisis
    st.markdown("### 🧠 Konfigurasi Analisis")
    analysis_options = st.multiselect(
        "Jenis Analisis:",
        [
            "Analisis Sentimen (Positif/Negatif)",
            "Analisis Emosi (Senang/Sedih/Marah)",
            "Word Cloud",
            "Distribusi Panjang Teks",
            "Engagement Analysis (Like, Retweet, Reply)",
        ],
        default=[
            "Analisis Sentimen (Positif/Negatif)",
            "Analisis Emosi (Senang/Sedih/Marah)",
            "Word Cloud",
            "Distribusi Panjang Teks",
            "Engagement Analysis (Like, Retweet, Reply)",
        ],
    )
    st.session_state.analysis_options = analysis_options

    tweet_language = st.selectbox("Bahasa Tweet:", ["Indonesia", "English", "Campuran"])
    use_indobert = st.checkbox("Gunakan IndoBERT (Akurasi tinggi, lebih lambat)")
    if use_indobert:
        from modules.sentiment_analyzer import indobert_available
        ok, msg = indobert_available()
        if not ok:
            st.caption(f"⚠️ {msg}")

    st.divider()

    # Tombol Aksi
    start_btn = st.button("🚀 Mulai Crawling & Analisis", type="primary", width="stretch")
    upload_btn = st.button("📂 Upload CSV yang sudah ada", width="stretch")

    uploaded_file = None
    if upload_btn:
        uploaded_file = st.file_uploader("Pilih file CSV:", type=["csv"], label_visibility="collapsed")

    # Analisis ulang file crawl sebelumnya di tweets-data/
    crawl_dir = Path(__file__).parent / "tweets-data"
    if crawl_dir.exists():
        existing_crawls = sorted(crawl_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if existing_crawls:
            with st.expander("📁 File crawl sebelumnya"):
                selected_crawl = st.selectbox(
                    "Pilih file:",
                    options=existing_crawls,
                    format_func=lambda p: p.name,
                )
                if st.button("🔄 Analisis ulang file ini", width="stretch"):
                    st.session_state["_reload_crawl"] = str(selected_crawl)


# ── Main Area ──────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">Dashboard Automation Sentiment Analyst</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Analisis sentimen dan emosi postingan Twitter secara otomatis</p>',
    unsafe_allow_html=True,
)

# Proses crawling
if start_btn:
    if not st.session_state.auth_token:
        st.error("❌ Masukkan Auth Token Twitter terlebih dahulu!")
        st.stop()

    if crawl_mode == "Keyword/Pencarian" and not keyword.strip():
        st.error("❌ Masukkan keyword pencarian terlebih dahulu!")
        st.stop()

    if crawl_mode == "Thread URL" and not thread_url.strip():
        st.error("❌ Masukkan URL thread terlebih dahulu!")
        st.stop()

    st.session_state.crawling_status = "running"
    estimated_minutes = max(1, limit // 50)

    with st.status("🔄 Sedang memproses...", expanded=True) as status:
        log_placeholder = st.empty()
        st.write(f"⏱️ Estimasi waktu: ~{estimated_minutes} menit untuk {limit} tweet")

        try:
            crawler = TwitterCrawler(auth_token=st.session_state.auth_token)
        except RuntimeError as e:
            st.error(f"❌ {e}")
            st.session_state.crawling_status = "error"
            st.stop()

        st.write("📡 Menghubungi Twitter API...")
        if crawl_mode == "Keyword/Pencarian":
            result = crawler.crawl_by_keyword(keyword.strip(), int(limit), filename.strip())
        else:
            result = crawler.crawl_by_thread(thread_url.strip(), int(limit), filename.strip())

        if result.get("stdout"):
            log_placeholder.code(result["stdout"][-2000:])
        if result.get("stderr"):
            # Tampilkan stderr kecuali hanya npm warnings
            stderr_lines = [
                ln for ln in result["stderr"].splitlines()
                if not ln.strip().lower().startswith("npm warn")
            ]
            if stderr_lines and not result["success"]:
                log_placeholder.code("\n".join(stderr_lines)[-2000:])

        if not result["success"]:
            error_msg = result["error"]
            if "token" in error_msg.lower() or "401" in error_msg:
                st.error("❌ Auth token tidak valid. Pastikan token masih aktif.")
            elif "timeout" in error_msg.lower():
                st.error("❌ Crawling timeout. Coba kurangi jumlah limit tweet.")
            elif "node" in error_msg.lower():
                st.error("❌ Node.js tidak ditemukan. Jalankan setup.sh terlebih dahulu.")
            else:
                st.error(f"❌ Crawling gagal:\n\n{error_msg}")
            st.session_state.crawling_status = "error"
            st.stop()

        for warning in result.get("warnings", []):
            st.warning(f"⚠️ {warning}")

        st.write(f"✅ Berhasil crawl {result['tweets_count']} tweets!")

        st.write("🧹 Membersihkan dan memproses teks...")
        df = read_harvest_csv(Path(result["file_path"]))
        if df is None:
            st.error("❌ Gagal membaca file CSV hasil crawling.")
            st.stop()
        try:
            df = run_analysis_pipeline(df, use_bert=use_indobert)
        except ValueError as e:
            st.error(f"❌ {e}")
            st.session_state.crawling_status = "error"
            st.stop()

        st.session_state.analyzed_data = df
        st.session_state.crawled_data = df
        st.session_state.crawling_status = "done"
        status.update(label="✅ Analisis selesai!", state="complete")

    st.toast("🎉 Dashboard berhasil diperbarui!", icon="🎉")
    st.rerun()

# Proses analisis ulang file crawl sebelumnya
if st.session_state.get("_reload_crawl"):
    crawl_path = Path(st.session_state.pop("_reload_crawl"))
    with st.spinner(f"Memproses {crawl_path.name}..."):
        df = read_harvest_csv(crawl_path)
        if df is not None and not df.empty:
            df = run_analysis_pipeline(df, use_bert=use_indobert)
            st.session_state.analyzed_data = df
            st.session_state.crawling_status = "done"
            st.toast(f"✅ {len(df)} tweet berhasil dianalisis!", icon="✅")
            st.rerun()
        else:
            st.error("❌ Gagal membaca file crawl.")

# Proses upload CSV
if uploaded_file is not None:
    with st.spinner("Memproses file CSV..."):
        uploaded_file.seek(0)
        df = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            for sep in (";", ",", "\t"):
                try:
                    uploaded_file.seek(0)
                    candidate = pd.read_csv(uploaded_file, delimiter=sep, encoding=encoding)
                    if len(candidate.columns) > 1:
                        df = candidate
                        break
                except Exception:
                    continue
            if df is not None:
                break

        if df is None:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="utf-8-sig")

        df = normalize_dataframe_columns(df)

        if df.empty:
            st.warning("⚠️ File CSV kosong.")
        else:
            df = run_analysis_pipeline(df, use_bert=use_indobert)
            st.session_state.analyzed_data = df
            st.session_state.crawling_status = "done"
            st.toast("CSV berhasil dianalisis!", icon="✅")
            st.rerun()

# Tampilkan hasil atau welcome
df = st.session_state.analyzed_data

if df is None or df.empty:
    render_welcome()
else:
    viz = DashboardVisualizer()
    metrics = viz.create_summary_metrics(df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "💬 Sentimen",
        "😊 Emosi",
        "☁️ Word Cloud",
        "📋 Data Mentah",
    ])

    with tab1:
        render_overview_tab(df, viz, metrics)
        if "Distribusi Panjang Teks" in st.session_state.analysis_options:
            st.plotly_chart(viz.plot_text_length_distribution(df), width="stretch", key="overview_text_length")

    with tab2:
        if "Analisis Sentimen (Positif/Negatif)" in st.session_state.analysis_options:
            render_sentiment_tab(df, viz)
        else:
            st.info("Aktifkan 'Analisis Sentimen' di sidebar untuk melihat tab ini.")

    with tab3:
        if "Analisis Emosi (Senang/Sedih/Marah)" in st.session_state.analysis_options:
            render_emotion_tab(df, viz)
        else:
            st.info("Aktifkan 'Analisis Emosi' di sidebar untuk melihat tab ini.")

    with tab4:
        if "Word Cloud" in st.session_state.analysis_options:
            render_wordcloud_tab(df, viz)
        else:
            st.info("Aktifkan 'Word Cloud' di sidebar untuk melihat tab ini.")

    with tab5:
        render_raw_data_tab(df)
