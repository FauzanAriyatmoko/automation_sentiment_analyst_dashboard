#!/bin/bash

echo "=== Installing Twitter Sentiment Dashboard ==="

# Install Python dependencies
pip install -r requirements.txt

# Dependensi IndoBERT (opsional, untuk mode akurasi tinggi)
pip install torch torchvision transformers

# Download NLTK data
python -c "
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
"

# Check Node.js
if ! command -v node &> /dev/null; then
    echo "Node.js not found. Installing..."
    curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
    sudo apt-get install -y nodejs
else
    echo "Node.js found: $(node -v)"
fi

echo "=== Setup Complete! Run: streamlit run app.py ==="
