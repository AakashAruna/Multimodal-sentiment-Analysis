# Multimodal Sentiment Analysis

A Deep Learning framework combining text, visual, and audio modalities using **XLM-RoBERTa**, **Vision Transformers (ViT)**, and **Graph Attention Networks (GAT)** for robust multimodal sentiment detection and explainability (SHAP).

## 🌟 Overview

Traditional sentiment analysis relies solely on text. This project fuses:
- **Audio Pipeline:** Mel-Spectrogram extraction fed into a 2D CNN architecture.
- **Visual Pipeline:** Middle-frame extraction processed via a pre-trained Vision Transformer (ViT).
- **Text Pipeline:** Whisper Speech-to-Text transcriptions processed via XLM-RoBERTa.
- **Fusion Layer:** Cross-attention mechanisms calculating inter-modality relevance, followed by a Graph Attention Network (GAT).

## 📁 Repository Structure

```
.
├── backend/                  # FastAPI backend server
│   ├── app.py                # Server routes & API endpoints
│   ├── models/               # Fusion & modality deep learning models
│   └── utils/                # Audio, visual, and explainability preprocessing
├── dashboard/                # Streamlit monitoring dashboard
├── frontend/                 # Interactive web interface (HTML/CSS/JS)
├── notebooks/                # Exploratory Data Analysis & experiments
├── outputs/                  # SHAP plots and evaluation metrics
├── processed/                # Preprocessed dataset metadata
├── train.py                  # Training pipeline script
├── Dockerfile                # Container deployment specification
└── requirements.txt          # Python dependencies
```

## 🛠️ Getting Started

### 1. Prerequisites
Ensure you have Python 3.9+ installed and a CUDA-capable GPU (recommended).

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/AakashAruna/Multimodal-sentiment-Analysis.git
cd Multimodal-sentiment-Analysis

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Backend API
```bash
uvicorn backend.app:app --reload --port 8000
```

### 4. Running the Dashboard
```bash
streamlit run dashboard/app.py
```

## 📊 Methodology & Explainability
- Mixed-precision **AdamW** optimizer for modality alignment.
- **SHAP** explainability to interpret visual, audio, and textual feature contributions.

## 📄 Research Draft
Refer to [`research_paper_draft.md`](research_paper_draft.md) for detailed abstract, architecture diagrams, and experimental results.
