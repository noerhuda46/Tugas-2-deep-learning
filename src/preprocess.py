import re
import html
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_dataset(path):
    df = pd.read_csv(path)
    if 'review' in df.columns and 'sentiment' in df.columns:
        return df[['review', 'sentiment']].copy()
    # try lowercase variants
    cols = [c.lower() for c in df.columns]
    mapping = {c: df.columns[i] for i, c in enumerate(cols)}
    return df[[mapping.get('review', df.columns[0]), mapping.get('sentiment', df.columns[1])]]


def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = html.unescape(text)
    # remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # remove non-letter characters (keep basic punctuation)
    text = re.sub(r"[^a-zA-Z0-9\s'.,!?]", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()


def prepare_tokenizer(texts, num_words=30000, oov_token='<OOV>'):
    tok = Tokenizer(num_words=num_words, oov_token=oov_token)
    tok.fit_on_texts(texts)
    return tok


def texts_to_padded_sequences(tokenizer, texts, maxlen=250):
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=maxlen, padding='post', truncating='post')


def split_data(df, test_size=0.1, val_size=0.1, random_state=42):
    X = df['review'].apply(clean_text).tolist()
    y = df['sentiment'].map(lambda s: 1 if str(s).lower().startswith('pos') else 0).tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    # further split train into train+val
    val_rel = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_rel, random_state=random_state, stratify=y_train)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
