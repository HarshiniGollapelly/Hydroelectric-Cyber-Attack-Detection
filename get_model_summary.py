import tensorflow as tf

model_paths = [
    "models/01_lstm_best.keras",
    "models/02_lstm_eo_best.keras",
    "models/05_lstm_gru_best.keras",
    "models/06_lstm_gru_eo_best.keras"
]

for path in model_paths:
    print("\n" + "=" * 80)
    print(path)
    print("=" * 80)

    model = tf.keras.models.load_model(path, compile=False)
    model.summary()