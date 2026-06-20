import os
import json
import numpy as np
import pandas as pd
from tensorflow import keras
import kerastuner as kt

from preprocess import load_dataset, split_data, prepare_tokenizer, texts_to_padded_sequences
from model import build_lstm_model


def model_builder(hp, vocab_size, maxlen):
    embedding_dim = hp.Choice('embedding_dim', [64, 128, 256])
    lstm_units = hp.Choice('lstm_units', [64, 128, 256])
    dropout = hp.Float('dropout', 0.1, 0.5, step=0.1)
    num_layers = hp.Int('num_layers', 1, 2)
    lr = hp.Choice('learning_rate', [1e-3, 5e-4, 1e-4])
    opt = hp.Choice('optimizer', ['adam', 'sgd'])

    model = build_lstm_model(vocab_size=vocab_size, embedding_dim=embedding_dim, maxlen=maxlen,
                             lstm_units=lstm_units, dropout=dropout, num_layers=num_layers,
                             learning_rate=lr, optimizer=opt)
    return model


def run_tuning(data_path, output_dir='outputs', maxlen=250, num_words=30000, seed=42, trials=12):
    os.makedirs(output_dir, exist_ok=True)
    df = load_dataset(data_path)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(df, random_state=seed)
    tokenizer = prepare_tokenizer(X_train, num_words=num_words)
    X_train_seq = texts_to_padded_sequences(tokenizer, X_train, maxlen=maxlen)
    X_val_seq = texts_to_padded_sequences(tokenizer, X_val, maxlen=maxlen)
    X_test_seq = texts_to_padded_sequences(tokenizer, X_test, maxlen=maxlen)

    vocab_size = min(num_words, len(tokenizer.word_index) + 1)

    tuner = kt.RandomSearch(
        lambda hp: model_builder(hp, vocab_size=vocab_size, maxlen=maxlen),
        objective='val_accuracy',
        max_trials=trials,
        executions_per_trial=1,
        directory=output_dir,
        project_name='imdb_lstm_tuning')

    tuner.search(X_train_seq, np.array(y_train), epochs=3, validation_data=(X_val_seq, np.array(y_val)), batch_size=32)

    # collect results
    results = []
    for trial in tuner.oracle.get_best_trials(num_trials=trials):
        vals = trial.hyperparameters.values
        score = trial.score
        row = dict(vals)
        row['score'] = score
        results.append(row)

    results_df = pd.DataFrame(results)
    results_csv = os.path.join(output_dir, 'tuning_results.csv')
    results_df.to_csv(results_csv, index=False)
    # save tokenizer for later
    tok_json = tokenizer.to_json()
    with open(os.path.join(output_dir, 'tokenizer.json'), 'w') as f:
        f.write(tok_json)

    return results_df, (X_test_seq, np.array(y_test))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to IMDB CSV')
    parser.add_argument('--out', default='outputs')
    parser.add_argument('--trials', type=int, default=12)
    args = parser.parse_args()
    run_tuning(args.data, output_dir=args.out, trials=args.trials)
