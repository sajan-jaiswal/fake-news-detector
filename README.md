# Fake News Detection System

A web app that checks whether English news text or a screenshot looks **Likely Real**, **Likely Fake** or **Uncertain**. It judges writing style and does **not** verify facts.

**Live demo:** https://fake-news-sajan.streamlit.app/


## Screenshots
![Home](screenshots/Home.png)
![Text Analysis](screenshots/Text%20Analysis.png)
![Image Analysis](screenshots/Image%20Analysis.png)
![Dashboard](screenshots/Dashboard.png)

## Features
- Text and screenshot (OCR) analysis
- Confidence score and influential words
- History and dashboard

## Tech Stack
Python, Scikit-learn, NLTK, Streamlit, Tesseract OCR, SQLite

## Results
TF-IDF + Linear SVM, using 38,600 cleaned articles: **98.59% test accuracy** on this dataset. Real-world accuracy is likely lower.

## Run Locally (Windows)
Install Python 3.13 and Tesseract OCR, then:

```
git clone https://github.com/sajan-jaiswal/fake-news-detector.git
cd fake-news-detector
py -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m nltk.downloader stopwords
venv\Scripts\streamlit run app.py
```

## Dataset
[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)