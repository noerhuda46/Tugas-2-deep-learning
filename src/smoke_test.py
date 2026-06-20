import pandas as pd
from src.preprocess import split_data, prepare_tokenizer, texts_to_padded_sequences
from src.model import build_lstm_model


def main():
    print('Loading sample of dataset (500 rows)')
    df = pd.read_csv('Data/IMDB Dataset-1.csv', nrows=500)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(df, test_size=0.1, val_size=0.1, random_state=42)
    print('Splits:', len(X_train), len(X_val), len(X_test))
    tokenizer = prepare_tokenizer(X_train, num_words=5000)
    X_seq = texts_to_padded_sequences(tokenizer, X_train, maxlen=100)
    vocab_size = min(5000, len(tokenizer.word_index) + 1)
    print('Vocab size:', vocab_size)
    model = build_lstm_model(vocab_size=vocab_size, embedding_dim=64, maxlen=100, lstm_units=64)
    model.summary()
    print('Smoke test finished successfully')


if __name__ == '__main__':
    main()
