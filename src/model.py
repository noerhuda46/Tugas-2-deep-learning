from tensorflow.keras import layers, models, optimizers


def build_lstm_model(vocab_size, embedding_dim=128, maxlen=250, lstm_units=128, dropout=0.3, num_layers=1, learning_rate=1e-3, optimizer='adam'):
    inp = layers.Input(shape=(maxlen,), dtype='int32')
    x = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=maxlen)(inp)
    for i in range(num_layers - 1):
        x = layers.LSTM(lstm_units, return_sequences=True)(x)
        x = layers.Dropout(dropout)(x)
    x = layers.LSTM(lstm_units)(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs=inp, outputs=out)

    if optimizer == 'adam':
        opt = optimizers.Adam(learning_rate=learning_rate)
    elif optimizer == 'sgd':
        opt = optimizers.SGD(learning_rate=learning_rate)
    else:
        opt = optimizers.Adam(learning_rate=learning_rate)

    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model
