# AI-Based Fake News Detection System Using NLP and OCR

## Goal
A web app that predicts whether English news looks real or fake. It does not verify facts.

## Features
- Text input: paste a headline, paragraph or article
- Image input: upload JPG, JPEG or PNG, extract text with Tesseract, let the user edit it, then analyse it with the same model
- Result: Likely Real, Likely Fake or Uncertain (low confidence or very short text)
- Show model confidence, the words that influenced the result, and a note that this is not fact verification
- Clear error messages for empty, unreadable or invalid input
- Dashboard: total and per-category counts, charts, model metrics
- History: saved text, prediction and date (SQLite)
- Pages: Home, Text Analysis, Image Analysis, Dashboard, History, About

## Technology
Python, Streamlit, Pandas, NumPy, NLTK, Scikit-learn, TF-IDF, Tesseract, Matplotlib, Joblib, SQLite

## Model
- Dataset: data/Fake.csv and data/True.csv
- Remove duplicates, Reuters tags and datelines
- Split train and test properly and avoid data leakage
- Compare Logistic Regression, Naive Bayes, Random Forest and calibrated Linear SVM
- Report accuracy, precision, recall, F1-score and confusion matrix

## Deliverables
Organised source code with comments, trained model, README with local setup steps, project report and screenshots
