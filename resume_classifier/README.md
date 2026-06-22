# AI Resume Classification System

Production-ready, beginner-friendly resume classification and scoring app built with Python, scikit-learn, Streamlit, PyMuPDF, OCR, and SQLite.

## Features

- Upload PDF resumes
- Extract text with PyMuPDF
- Fall back to OCR with pytesseract for scanned PDFs
- Clean and preprocess text
- Train a multi-class classifier with TF-IDF + Logistic Regression
- Predict resume category and confidence
- Score resumes out of 100
- Compare resumes to a job description
- Show missing skills, strengths, weaknesses, and improvement tips
- Store every analysis in SQLite for history tracking
- Version trained models and vectorizers
- Optional future-ready DistilBERT training module

## Project Structure

```text
resume_classifier/
  data/
    resumes/
      Data Science/
      Machine Learning/
      Full Stack Developer/
      Frontend Developer/
      Backend Developer/
      DevOps Engineer/
      Cloud Engineer/
      Cyber Security/
      Mobile App Developer/
      UI_UX Designer/
  models/
  uploads/
  src/
    app.py
    bert_classifier.py
    config.py
    data_loader.py
    evaluate.py
    predict.py
    preprocess.py
    scoring.py
    skill_extractor.py
    storage.py
    text_extractor.py
    train.py
    utils.py
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Install system tools for OCR if needed:
- Tesseract OCR must be installed and available on PATH.
- On Windows, point `pytesseract.pytesseract.tesseract_cmd` to the executable if needed.

## Dataset Layout

Place resume PDFs inside category folders under `data/resumes/`.

Example:

```text
data/resumes/Data Science/sample1.pdf
data/resumes/Backend Developer/sample2.pdf
data/resumes/DevOps Engineer/sample3.pdf
```

You can mix PDFs and plain text files while prototyping.

## Train the Model

```bash
python src/train.py
```

This trains the classifier, prints metrics, and saves the latest model and vectorizer into `models/`.

## Predict from the CLI

```bash
python src/predict.py --file path/to/resume.pdf
```

Optional job description input:

```bash
python src/predict.py --file path/to/resume.pdf --jd path/to/job_description.txt
```

## Run the Streamlit App

```bash
streamlit run src/app.py
```

The app supports:

- Resume PDF upload
- Resume extraction
- Category prediction
- Confidence display
- Skill detection
- Resume scoring dashboard
- Job description comparison
- Analysis history from SQLite

## Score Breakdown

The total resume score is computed from:

- Skills Match: 40 points
- Experience: 20 points
- Education: 10 points
- Resume Structure: 10 points
- Projects: 10 points
- ATS Compatibility: 10 points

## SQLite History

Every analysis is saved in `data/resume_history.db`. The app shows recent analyses in the sidebar history view.

## Model Versioning

Each training run saves versioned artifacts with timestamps, plus `latest_model.joblib` and `latest_vectorizer.joblib` shortcuts for inference.

## Future BERT Upgrade

`src/bert_classifier.py` contains a complete DistilBERT training pipeline using HuggingFace Transformers. It is optional and intended for future upgrades when you want to move beyond TF-IDF + Logistic Regression.

## Notes

- If OCR is not available, scanned PDFs will still be processed, but the OCR fallback may fail gracefully.
- The default classifier is Logistic Regression because it is fast, stable, and easy to debug.
- The code is modular so you can replace the classifier later without changing the app flow.
