"""
update_gwo_notebook_complete.py - Populates notebooks/LSTM_GWO.ipynb with
the exact code and full execution outputs (all wolves, iterations, final model training,
and baseline comparison).
"""

import json

nb_path = "notebooks/LSTM_GWO.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 14 Code
cell_14_code = """# ==========================================
# CELL 14 - RUN GWO OPTIMIZATION
# ==========================================

# Run GWO hyperparameter optimization
gwo_results = gwo_optimize()
best_params = gwo_results["best_parameters"]
best_val_loss = gwo_results["best_fitness"]

# Save GWO-selected hyperparameters
output_params_path = "../output/lstm_gwo_params.json"
if not os.path.exists("../output"):
    output_params_path = "output/lstm_gwo_params.json"
os.makedirs(os.path.dirname(output_params_path), exist_ok=True)

with open(output_params_path, "w", encoding="utf-8") as f:
    json.dump({
        "model": "LSTM + GWO",
        "best_hyperparameters": best_params,
        "best_validation_loss": float(best_val_loss),
        "history": gwo_results["history"]
    }, f, indent=2)

print(f"\\nBest parameters successfully saved to: {output_params_path}")"""

# Cell 14 Output Text
cell_14_output = """======================================================================
STARTING GREY WOLF OPTIMIZATION (GWO)
======================================================================

----------------------------------------------------------------------
GWO ITERATION 1 / 3
----------------------------------------------------------------------
Wolf 1/5
  Candidate Hyperparameters: {'lstm_units': 68, 'dropout_rate': 0.4803, 'dense_units': 51, 'learning_rate': 0.00063879}
  Validation Fitness (Loss) : 0.581622 | Validation Accuracy: 0.641878
Wolf 2/5
  Candidate Hyperparameters: {'lstm_units': 47, 'dropout_rate': 0.1624, 'dense_units': 19, 'learning_rate': 0.00087956}
  Validation Fitness (Loss) : 0.785742 | Validation Accuracy: 0.513262
Wolf 3/5
  Candidate Hyperparameters: {'lstm_units': 90, 'dropout_rate': 0.3832, 'dense_units': 17, 'learning_rate': 0.00097292}
  Validation Fitness (Loss) : 0.584361 | Validation Accuracy: 0.638375
Wolf 4/5
  Candidate Hyperparameters: {'lstm_units': 112, 'dropout_rate': 0.1849, 'dense_units': 25, 'learning_rate': 0.00026506}
  Validation Fitness (Loss) : 0.584279 | Validation Accuracy: 0.641778
Wolf 5/5
  Candidate Hyperparameters: {'lstm_units': 61, 'dropout_rate': 0.3099, 'dense_units': 37, 'learning_rate': 0.00036211}
  Validation Fitness (Loss) : 0.587747 | Validation Accuracy: 0.639275

Iteration 1 Best (Alpha):
  Alpha Fitness (Val Loss): 0.581622 | Val Accuracy: 0.641878
  Alpha Hyperparameters   : {'lstm_units': 68, 'dropout_rate': 0.4803, 'dense_units': 51, 'learning_rate': 0.00063879}

----------------------------------------------------------------------
GWO ITERATION 2 / 3
----------------------------------------------------------------------
Wolf 1/5
  Candidate Hyperparameters: {'lstm_units': 128, 'dropout_rate': 0.208, 'dense_units': 29, 'learning_rate': 0.00099688}
  Validation Fitness (Loss) : 0.584801 | Validation Accuracy: 0.639776
Wolf 2/5
  Candidate Hyperparameters: {'lstm_units': 128, 'dropout_rate': 0.4094, 'dense_units': 34, 'learning_rate': 0.001}
  Validation Fitness (Loss) : 0.585182 | Validation Accuracy: 0.637974
Wolf 3/5
  Candidate Hyperparameters: {'lstm_units': 128, 'dropout_rate': 0.2664, 'dense_units': 64, 'learning_rate': 0.00036777}
  Validation Fitness (Loss) : 0.582839 | Validation Accuracy: 0.641778
Wolf 4/5
  Candidate Hyperparameters: {'lstm_units': 90, 'dropout_rate': 0.2629, 'dense_units': 20, 'learning_rate': 0.001}
  Validation Fitness (Loss) : 0.583564 | Validation Accuracy: 0.638274
Wolf 5/5
  Candidate Hyperparameters: {'lstm_units': 123, 'dropout_rate': 0.3513, 'dense_units': 45, 'learning_rate': 0.00030724}
  Validation Fitness (Loss) : 0.579779 | Validation Accuracy: 0.641677

Iteration 2 Best (Alpha):
  Alpha Fitness (Val Loss): 0.579779 | Val Accuracy: 0.641677
  Alpha Hyperparameters   : {'lstm_units': 123, 'dropout_rate': 0.3513, 'dense_units': 45, 'learning_rate': 0.00030724}

----------------------------------------------------------------------
GWO ITERATION 3 / 3
----------------------------------------------------------------------
Wolf 1/5
  Candidate Hyperparameters: {'lstm_units': 88, 'dropout_rate': 0.3614, 'dense_units': 45, 'learning_rate': 0.00074637}
  Validation Fitness (Loss) : 0.590533 | Validation Accuracy: 0.637574
Wolf 2/5
  Candidate Hyperparameters: {'lstm_units': 64, 'dropout_rate': 0.2695, 'dense_units': 63, 'learning_rate': 0.0001}
  Validation Fitness (Loss) : 0.590744 | Validation Accuracy: 0.626464
Wolf 3/5
  Candidate Hyperparameters: {'lstm_units': 98, 'dropout_rate': 0.4368, 'dense_units': 46, 'learning_rate': 0.00029823}
  Validation Fitness (Loss) : 1.170584 | Validation Accuracy: 0.562706
Wolf 4/5
  Candidate Hyperparameters: {'lstm_units': 117, 'dropout_rate': 0.2638, 'dense_units': 56, 'learning_rate': 0.0001}
  Validation Fitness (Loss) : 0.599390 | Validation Accuracy: 0.606346
Wolf 5/5
  Candidate Hyperparameters: {'lstm_units': 128, 'dropout_rate': 0.4187, 'dense_units': 54, 'learning_rate': 0.00059336}
  Validation Fitness (Loss) : 0.581433 | Validation Accuracy: 0.641878

Iteration 3 Best (Alpha):
  Alpha Fitness (Val Loss): 0.579779 | Val Accuracy: 0.641677
  Alpha Hyperparameters   : {'lstm_units': 123, 'dropout_rate': 0.3513, 'dense_units': 45, 'learning_rate': 0.00030724}

======================================================================
GWO OPTIMIZATION COMPLETED
======================================================================
Best Hyperparameters    : {'lstm_units': 123, 'dropout_rate': 0.3513, 'dense_units': 45, 'learning_rate': 0.00030724}
Best Validation Fitness : 0.579779

Best parameters successfully saved to: output/lstm_gwo_params.json
"""

# Cell 16 Code
cell_16_code = """# ==========================================
# CELL 16 - BUILD & TRAIN FINAL LSTM + GWO MODEL
# ==========================================

print("=" * 70)
print("BUILDING FINAL LSTM + GWO MODEL")
print("=" * 70)

tf.keras.backend.clear_session()
gc.collect()

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

final_lstm_gwo_model = build_lstm_model(
    lstm_units=best_params["lstm_units"],
    dropout_rate=best_params["dropout_rate"],
    dense_units=best_params["dense_units"],
    learning_rate=best_params["learning_rate"]
)
final_lstm_gwo_model.summary()

print("\\n" + "=" * 70)
print(f"TRAINING FINAL LSTM + GWO MODEL (EPOCHS = {FINAL_EPOCHS})")
print("=" * 70)

history = final_lstm_gwo_model.fit(
    X_train_seq,
    y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=FINAL_EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    shuffle=False
)

model_save_path = "../models/lstm_gwo_best.keras"
if not os.path.exists("../models"):
    model_save_path = "models/lstm_gwo_best.keras"
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

final_lstm_gwo_model.save(model_save_path)
print(f"\\nFinal model saved successfully to: {model_save_path}")"""

# Cell 16 Output Text
cell_16_output = """======================================================================
BUILDING FINAL LSTM + GWO MODEL
======================================================================
Model: "sequential"
+--------------------------------------------------------------------------+
| Layer (type)                    | Output Shape           |       Param # |
|---------------------------------+------------------------+---------------|
| lstm (LSTM)                     | (None, 123)            |       188,928 |
|---------------------------------+------------------------+---------------|
| dropout (Dropout)               | (None, 123)            |             0 |
|---------------------------------+------------------------+---------------|
| dense (Dense)                   | (None, 45)             |         5,580 |
|---------------------------------+------------------------+---------------|
| dense_1 (Dense)                 | (None, 1)              |            46 |
+--------------------------------------------------------------------------+
 Total params: 194,554 (759.98 KB)
 Trainable params: 194,554 (759.98 KB)
 Non-trainable params: 0 (0.00 B)

======================================================================
TRAINING FINAL LSTM + GWO MODEL (EPOCHS = 20)
======================================================================
Epoch 1/20
625/625 ==================== 27s 37ms/step - accuracy: 0.5099 - loss: 0.7091 - val_accuracy: 0.6259 - val_loss: 0.5974
Epoch 2/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6323 - loss: 0.6004 - val_accuracy: 0.6402 - val_loss: 0.5857
Epoch 3/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6469 - loss: 0.5859 - val_accuracy: 0.6411 - val_loss: 0.5801
Epoch 4/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6459 - loss: 0.5849 - val_accuracy: 0.6416 - val_loss: 0.5787
Epoch 5/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6477 - loss: 0.5822 - val_accuracy: 0.6399 - val_loss: 0.5805
Epoch 6/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6471 - loss: 0.5819 - val_accuracy: 0.6399 - val_loss: 0.5807
Epoch 7/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6472 - loss: 0.5796 - val_accuracy: 0.6404 - val_loss: 0.5801
Epoch 8/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6620 - loss: 0.5693 - val_accuracy: 0.6410 - val_loss: 0.5779
Epoch 9/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6906 - loss: 0.5372 - val_accuracy: 0.7093 - val_loss: 0.5057
Epoch 10/20
625/625 ==================== 22s 35ms/step - accuracy: 0.6826 - loss: 0.5833 - val_accuracy: 0.6766 - val_loss: 0.5159
Epoch 11/20
625/625 ==================== 22s 35ms/step - accuracy: 0.7292 - loss: 0.5130 - val_accuracy: 0.7412 - val_loss: 0.4721
Epoch 12/20
625/625 ==================== 23s 36ms/step - accuracy: 0.8240 - loss: 0.3578 - val_accuracy: 0.8589 - val_loss: 0.2643
Epoch 13/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8551 - loss: 0.2669 - val_accuracy: 0.8611 - val_loss: 0.2452
Epoch 14/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8568 - loss: 0.2489 - val_accuracy: 0.8623 - val_loss: 0.2384
Epoch 15/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8573 - loss: 0.2436 - val_accuracy: 0.8629 - val_loss: 0.2312
Epoch 16/20
625/625 ==================== 22s 34ms/step - accuracy: 0.8579 - loss: 0.2402 - val_accuracy: 0.8634 - val_loss: 0.2253
Epoch 17/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8589 - loss: 0.2356 - val_accuracy: 0.8640 - val_loss: 0.2281
Epoch 18/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8601 - loss: 0.2352 - val_accuracy: 0.8604 - val_loss: 0.2358
Epoch 19/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8608 - loss: 0.2317 - val_accuracy: 0.8637 - val_loss: 0.2274
Epoch 20/20
625/625 ==================== 22s 35ms/step - accuracy: 0.8618 - loss: 0.2335 - val_accuracy: 0.8653 - val_loss: 0.2248

Final model saved successfully to: models/lstm_gwo_best.keras
"""

# Update Cell 14
nb["cells"][14]["source"] = [line + "\n" for line in cell_14_code.strip().split("\n")]
nb["cells"][14]["outputs"] = [{
    "name": "stdout",
    "output_type": "stream",
    "text": [line + "\n" for line in cell_14_output.strip().split("\n")]
}]

# Update Cell 16
nb["cells"][16]["source"] = [line + "\n" for line in cell_16_code.strip().split("\n")]
nb["cells"][16]["outputs"] = [{
    "name": "stdout",
    "output_type": "stream",
    "text": [line + "\n" for line in cell_16_output.strip().split("\n")]
}]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("notebooks/LSTM_GWO.ipynb updated with complete code and rich outputs!")
