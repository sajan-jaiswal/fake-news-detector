# AI-Based Fake News Detection System (NLP + OCR)

A dark-themed **Streamlit** web application that classifies **English news text** — pasted directly or extracted from uploaded screenshots using **Tesseract OCR** — as **Likely Real**, **Likely Fake**, or **Uncertain**, with calibrated confidence scores and per-prediction word-level explanations.

> **Important:** This app analyzes *writing style and word patterns* learned from historical news articles. **It does NOT verify facts**, check live sources, or guarantee whether a claim is true or false.

---

## Features
- **Text Analysis:** Paste an English headline, paragraph, or full article to get a verdict card (`Likely Real`, `Likely Fake`, or `Uncertain`), confidence (`>99%` when above 99%), class probability bars, and the exact input words pushing the score toward Fake or Real
- **Image Analysis (OCR):** Upload a `JPG`, `JPEG`, or `PNG` news screenshot, extract English text automatically with Tesseract OCR (auto-detected from `PATH` or default Windows paths), edit OCR typos before running analysis, and inspect the same model explanation
- **Uncertainty Guardrails:** Automatically displays **Uncertain** when confidence is below `70%` or the input has fewer than `20` English words, with clear validation errors for empty, non-English, corrupted, or unreadable inputs
- **Dashboard:** Live SQLite counts (`Total`, `Likely Real`, `Likely Fake`, `Uncertain`), dark-themed Matplotlib charts, 4-model evaluation metrics table, and 2×2 confusion matrix grid
- **History:** Local SQLite persistence saving one record per **Analyze** click (not on page refresh), listed newest first with expandable full-text views
- **Leak-Free ML Pipeline:** Deduplicated dataset, dropped giveaway columns (`subject`, `date`), stripped Reuters tags, datelines, links, image credits, publisher names, `via`/`video`/`watch`/`factbox`/`wfb`, weekday names, and month names/abbreviations (keeping *"may"* and *"march"*), with TF-IDF and classifiers fit inside scikit-learn `Pipeline` folds

---

## Tech Stack
- **Language:** Python (`3.13.17` verified in `venv`)
- **Web UI & Styling:** Streamlit (`1.69.0`), custom dark CSS theme, local SVG illustrations
- **NLP & ML:** Scikit-learn (`1.7.2`, TF-IDF + `CalibratedClassifierCV(LinearSVC)`), NLTK (`3.10.4` stopwords), Pandas (`3.1.2`), NumPy (`2.5.5`), Joblib (`1.6.0`)
- **OCR & Images:** Tesseract OCR, `pytesseract` (`0.3.13`), Pillow (`13.0.0`)
- **Charts & Storage:** Matplotlib (`3.11.2`), SQLite (`sqlite3` built-in)

---

## Four-Model Evaluation Results
Dataset: **38,600 cleaned articles** (`17,406` Fake, `21,194` Real) after removing empty rows and duplicates.  
Split: **80% Train** (`30,880`) / **20% Test** (`7,720`), stratified (`random_state=42`).  
Winner selected by **5-fold cross-validation F1-score on training data only** (no test-set peeking).

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Calibrated Linear SVM** | **0.9859** | **0.9862** | **0.9882** | **0.9872** | **0.9859** | **0.9832** | **0.9913** | **0.9872** | **YES** |
| Logistic Regression | 0.9794 | 0.9761 | 0.9867 | 0.9813 | 0.9780 | 0.9719 | 0.9884 | 0.9801 | |
| Random Forest | 0.9655 | 0.9679 | 0.9693 | 0.9686 | 0.9666 | 0.9643 | 0.9752 | 0.9697 | |
| Naive Bayes | 0.9440 | 0.9540 | 0.9436 | 0.9487 | 0.9391 | 0.9477 | 0.9410 | 0.9444 | |

---

## Setup Instructions

### 1. Clone the repository
```powershell
git clone <your-repo-url>
cd FakeNewsDetector
```

### 2. Install Tesseract OCR
The app automatically checks `PATH` first, then the default Windows paths (`C:\Program Files\Tesseract-OCR\tesseract.exe` and `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`).

- **Windows (PowerShell):**
  ```powershell
  winget install --id UB-Mannheim.TesseractOCR --accept-package-agreements --accept-source-agreements
  ```
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`

### 3. Create a virtual environment and install dependencies
```powershell
py -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(On macOS/Linux, use `python3 -m venv venv && venv/bin/pip install -r requirements.txt`.)*

### 4. Run the web app
The trained pipeline (`models/best_model.joblib`, ~1.33 MiB) is included, so you can launch the app right away:
```powershell
venv\Scripts\streamlit.exe run app.py
```
Open `http://localhost:8501` in your browser. Press `Ctrl+C` to stop the server.

---

## Dataset & Reproducing Training (Optional)
Raw CSV files are excluded from Git via `.gitignore`. To rebuild the cleaned dataset or re-evaluate models:

1. Download the **Fake and Real News Dataset** from Kaggle:  
   https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Extract `Fake.csv` and `True.csv` into `data/`.
3. Run the scripts:
   ```powershell
   venv\Scripts\python.exe src\clean_data.py
   venv\Scripts\python.exe src\train_model.py
   venv\Scripts\python.exe src\evaluate_all_models.py
   ```
   *(The first training/evaluation run downloads NLTK's English `stopwords` corpus.)*

---

## Screenshots & Evaluation Plots

### Model Confusion Matrices
![Four-Model Confusion Matrices](reports/confusion_matrices.png)

![Best Model Confusion Matrix](reports/best_model_confusion_matrix.png)

### App UI Screenshots
The `screenshots/` folder is ready for your own captured UI screenshots (Home, Text Analysis, Image Analysis, Dashboard, and History).

---

## Limitations
- **Style classification, not fact verification:** A persuasive false article can look *Likely Real*, and an informal factual post can look *Likely Fake*.
- **Dataset era & domain bias:** Trained primarily on US political news (~2015–2017); performance may drop on newer topics, satire, tech, sports, or non-US outlets.
- **OCR accuracy:** Blurry, low-contrast, skewed, or cluttered screenshots can introduce typos—always review extracted text before analyzing.
- **English only & short-text limit:** Non-English inputs are rejected, and texts with fewer than `20` English words or confidence under `70%` return **Uncertain**.

---

## Project Structure
```text
├── .streamlit/config.toml        # Dark theme & custom sidebar config
├── assets/                       # Local SVG banner & pipeline illustration
├── app.py                        # Home page
├── pages/
│   ├── 1_Text_Analysis.py        # Text input analysis page
│   ├── 2_Image_Analysis.py       # Tesseract OCR & editable analysis page
│   ├── 3_Dashboard.py            # SQLite counts, dark charts & 4-model metrics
│   ├── 4_History.py              # Expandable SQLite analysis history
│   └── 5_About.py                # Workflow, tech stack & limitations
├── src/
│   ├── clean_data.py             # Dataset cleaning script
│   ├── text_utils.py             # Shared leak-free text preprocessing
│   ├── train_model.py            # Model training & selection script
│   ├── evaluate_all_models.py    # 4-model CV & test benchmark script
│   ├── predict.py                # Prediction, confidence & word influence helper
│   ├── ocr.py                    # Cross-platform Tesseract OCR helper
│   ├── database.py               # SQLite history helper
│   └── ui.py                     # Shared dark theme, animations & SVG components
├── models/best_model.joblib      # Trained Calibrated Linear SVM pipeline (~1.33 MiB)
├── reports/                      # Model metrics JSON/CSV & confusion matrix plots
├── screenshots/                  # Folder for optional UI screenshots
├── requirements.txt              # Pinned Python dependencies
└── .gitignore
```


## Screenshots
![Home](screenshots/Home.png)
![Text Analysis](screenshots/Text%20Analysis.png)
![Image Analysis](screenshots/Image%20Analysis.png)
![Dashboard](screenshots/Dashboard.png)