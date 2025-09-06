# 
"""
Spam Email Detector - end-to-end example.

Expected CSV format (spam.csv):
 - A column 'text' with the email/SMS text
 - A column 'label' with values like 'spam' or 'ham' (or 1/0)

Usage:
    python spam_detector.py --data spam.csv --model_out spam_model.joblib

This script:
 - Loads data
 - Preprocesses text
 - Vectorizes using TF-IDF with n-grams
 - Trains classifiers and prints metrics
 - Saves best model & vectorizer to disk
"""

import argparse
import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def clean_text(text):
    """Basic text cleanup: lower, remove URLs, emails, non-alphanum (keep spaces)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)      # remove URLs
    text = re.sub(r'\S+@\S+', ' ', text)              # remove emails
    text = re.sub(r'[^a-z0-9\s]', ' ', text)          # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_data(path, text_col='text', label_col='label'):
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV must contain columns '{text_col}' and '{label_col}'. Found: {df.columns.tolist()}")
    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str).apply(clean_text)
    # normalize labels to 0/1
    labels = df[label_col].astype(str).str.lower().map(lambda x: 1 if x in ['spam','1','true','t','yes'] else 0)
    return df[text_col].values, labels.values

def train_and_evaluate(X_train, X_test, y_train, y_test, out_model_path=None):
    # pipeline with TF-IDF (word ngrams and char ngrams optional)
    vect = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)  # word unigrams + bigrams
    # Try a couple of classifiers and pick best by F1 (you can grid search for hyperparams)
    candidates = {
        'LogisticRegression': LogisticRegression(max_iter=2000, class_weight='balanced', solver='liblinear'),
        'NaiveBayes': MultinomialNB(),
        'LinearSVM': LinearSVC(class_weight='balanced', max_iter=2000)
    }

    best_model = None
    best_score = -1
    results = {}
    for name, clf in candidates.items():
        pipe = Pipeline([
            ('tfidf', vect),
            ('clf', clf)
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)
        f1 = report['1']['f1'] if '1' in report else report.get('spam', {}).get('f1-score', 0)
        results[name] = {'accuracy': acc, 'f1': f1, 'report': report}
        print(f"\n---- {name} ----")
        print(f"Accuracy: {acc:.4f}, Spam F1: {f1:.4f}")
        print(classification_report(y_test, preds, zero_division=0))
        if f1 > best_score:
            best_score = f1
            best_model = pipe

    print("\nSummary of candidate models:")
    for k,v in results.items():
        print(f"{k}: accuracy={v['accuracy']:.4f}, spam_f1={v['f1']:.4f}")

    if out_model_path and best_model is not None:
        # save pipeline (vectorizer + model)
        joblib.dump(best_model, out_model_path)
        print(f"Saved best model to {out_model_path} (best F1={best_score:.4f})")

    return best_model, results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to CSV with text and label columns')
    parser.add_argument('--text_col', type=str, default='text')
    parser.add_argument('--label_col', type=str, default='label')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--model_out', type=str, default='spam_model.joblib')
    args = parser.parse_args()

    X, y = load_data(args.data, text_col=args.text_col, label_col=args.label_col)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size,
                                                        stratify=y, random_state=args.random_state)
    print(f"Loaded {len(X)} samples: train={len(X_train)}, test={len(X_test)} (spam ratio in train: {y_train.mean():.3f})")
    model, results = train_and_evaluate(X_train, X_test, y_train, y_test, out_model_path=args.model_out)

if __name__ == "__main__":
    main()
