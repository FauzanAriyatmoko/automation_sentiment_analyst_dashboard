# Dashboard Automation Sentiment Analyst

Dashboard analisis sentimen dan emosi tweet Twitter/X berbasis **Streamlit** dengan crawling otomatis via **tweet-harvest**.

## Fitur

- Crawling tweet berdasarkan **keyword** atau **thread URL**
- Preprocessing teks bahasa Indonesia (Sastrawi, NLTK, slang dictionary)
- Analisis sentimen (Positif / Negatif / Netral) — rule-based atau IndoBERT
- Analisis emosi (Senang, Sedih, Marah, Takut, Kaget, Netral)
- Visualisasi interaktif: pie chart, timeline, engagement scatter, word cloud
- Upload CSV existing atau demo dengan data dummy
- Download hasil analisis sebagai CSV

## Struktur Proyek

```
twitter_sentiment_dashboard/
├── app.py                    # Entry point Streamlit
├── requirements.txt
├── setup.sh
├── modules/
│   ├── crawler.py            # Crawling via tweet-harvest
│   ├── preprocessor.py       # Preprocessing teks Indonesia
│   ├── sentiment_analyzer.py # Analisis sentimen & emosi
│   └── visualizer.py         # Chart & word cloud
├── data/tweets-data/         # Output CSV crawling
├── assets/stopwords_id.txt   # Stopwords tambahan
└── config/slang_dict.json    # Kamus slang Indonesia
```

## Persyaratan

- Python 3.10+
- Node.js 18+ (untuk tweet-harvest)
- Auth Token Twitter/X (cookie `auth_token` dari twitter.com)

## Instalasi

```bash
cd twitter_sentiment_dashboard
chmod +x setup.sh
./setup.sh
```

Atau manual:

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## Menjalankan Dashboard

```bash
cd twitter_sentiment_dashboard
streamlit run app.py
```

Dashboard akan terbuka di `http://localhost:8501`.

## Cara Menggunakan

1. Buka dashboard di browser
2. Masukkan **Auth Token** Twitter/X di sidebar (lihat instruksi di expander)
3. Pilih mode crawling: **Keyword** atau **Thread URL**
4. Atur limit tweet dan nama file output
5. Klik **🚀 Mulai Crawling & Analisis**
6. Hasil analisis tampil di 5 tab: Overview, Sentimen, Emosi, Word Cloud, Data Mentah

### Demo Tanpa Crawling

Klik **🧪 Muat Data Dummy (Demo)** di halaman welcome untuk melihat dashboard dengan data contoh.

### Upload CSV

Klik **📂 Upload CSV yang sudah ada**, lalu pilih file CSV dengan kolom `full_text` (delimiter `;` atau `,`).

## Keamanan

- Auth token **tidak disimpan** ke file, database, atau log
- Token hanya disimpan di `st.session_state` selama sesi aktif
- Gunakan token dengan bijak — hanya untuk keperluan edukasi/penelitian

## Lisensi & Catatan

Proyek ini dibuat untuk keperluan **edukasi dan penelitian**. Pastikan penggunaan crawling tweet mematuhi Terms of Service Twitter/X.
