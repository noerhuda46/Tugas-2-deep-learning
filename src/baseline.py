import os
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib


def clean_text_simple(text):
    if not isinstance(text, str):
        return ''
    return text.replace('<br />', ' ').lower()


def run_baseline(data_path='Data/IMDB Dataset-1.csv', out_dir='outputs/baseline'):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    df = df[['review', 'sentiment']].copy()
    df['review'] = df['review'].apply(clean_text_simple)
    df['label'] = df['sentiment'].map(lambda s: 1 if str(s).lower().startswith('pos') else 0)

    X_train, X_test, y_train, y_test = train_test_split(df['review'], df['label'], test_size=0.2, random_state=42, stratify=df['label'])

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X_train_tfidf = vec.fit_transform(X_train)
    X_test_tfidf = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_tfidf, y_train)

    preds = clf.predict(X_test_tfidf)

    results = {
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds),
        'recall': recall_score(y_test, preds),
        'f1': f1_score(y_test, preds),
        'confusion_matrix': confusion_matrix(y_test, preds).tolist()
    }

    with open(os.path.join(out_dir, 'baseline_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    joblib.dump(vec, os.path.join(out_dir, 'tfidf_vectorizer.joblib'))
    joblib.dump(clf, os.path.join(out_dir, 'logreg.joblib'))

    print('Baseline results saved to', out_dir)
    print(results)


if __name__ == '__main__':
    run_baseline()
