# AI-Based Scam Message Detection App

An offline, open-source web application that detects scam, phishing, and spam messages using a TF-IDF + scikit-learn classifier combined with interpretable heuristic red-flag rules.

## Overview
Scam messages often rely on urgency, credential requests, shortened URLs, or unrealistic rewards. This app trains a local NLP model on labeled messages (sample dataset included out of the box) and provides risk scores, red-flag breakdowns, and batch CSV scanning.

## Features
- **Single Message Analyzer:** Instant scam probability score, risk tier, progress bar, and preset test messages.
- **Interpretable Red Flags:** Highlights urgency cues, suspicious links, financial/credential requests, prize/crypto bait, and job scams.
- **Batch CSV Scanning:** Score bulk message exports and download results as CSV.
- **Model Switching & Custom Data:** Toggle between Logistic Regression and Multinomial Naive Bayes, or upload a custom training CSV.

## Tech Stack
- Python 3.10+
- Streamlit
- scikit-learn
- pandas & NumPy

## Project Structure
```text
scam_detector_app/
├── app.py                  # Streamlit UI and workflows
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── data/
│   └── sample_messages.csv # Ready-to-run labeled SMS/message dataset
└── src/
    ├── __init__.py
    └── detector.py         # ML pipeline, evaluation, and red-flag rules
```

## Setup & Run
```bash
cd scam_detector_app
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
