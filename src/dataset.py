"""
dataset.py - Canonical Data Preprocessing Pipeline for Hydroelectric Cybersecurity Detection.

Dataset: data/processed/cleaned_dataset.csv (100,000 samples, 260 features, 1 Label column).
Split Protocol: Chronological 80% Training (first 80,000) / 10% Validation (next 10,000) / 10% Test (final 10,000).
Scaler Protocol: StandardScaler fitted ONLY on training data (X_train).
Sequences Protocol: sequence_length=10 sliding windows created strictly within each partition.
No sequence ever crosses a split boundary.
Sequence label corresponds strictly to the final timestep observation.
"""

import os
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler


def load_raw_cleaned_data(csv_path="data/processed/cleaned_dataset.csv"):
    """Load the canonical cleaned dataset and verify its structure."""
    if not os.path.exists(csv_path):
        # Fallback if running from a subdirectory
        alt_path = os.path.join("..", csv_path)
        if os.path.exists(alt_path):
            csv_path = alt_path
        else:
            raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Label"])
    y = df["Label"].values.astype(np.int64)
    return X, y, df


def create_sequences(X_data, y_data, sequence_length=10):
    """
    Create temporal sequences for recurrent models strictly within a single partition.

    Args:
        X_data: 2D array of shape (N_samples, N_features).
        y_data: 1D array of shape (N_samples,).
        sequence_length: Number of consecutive observations per sequence window.

    Returns:
        X_seq: 3D array of shape (N_samples - sequence_length + 1, sequence_length, N_features).
        y_seq: 1D array of shape (N_samples - sequence_length + 1,), containing the label
               of the final timestep of each sequence window.
    """
    assert len(X_data) == len(y_data), "X and y must have the same length"
    assert len(X_data) >= sequence_length, f"Data length ({len(X_data)}) must be >= sequence_length ({sequence_length})"

    # Efficient vectorised sliding window creation
    sub_windows = sliding_window_view(X_data, window_shape=sequence_length, axis=0)
    # Shape after sliding_window_view: (N - sequence_length + 1, features, sequence_length)
    # Swap axes 1 and 2 to obtain: (N - sequence_length + 1, sequence_length, features)
    X_seq = np.swapaxes(sub_windows, 1, 2).astype(np.float32)
    # Sequence label corresponds strictly to the final timestep observation
    y_seq = np.asarray(y_data[sequence_length - 1:], dtype=np.int32)

    return X_seq, y_seq


def get_unified_split_data(csv_path="data/processed/cleaned_dataset.csv", sequence_length=10):
    """
    Produce the canonical chronological 80/10/10 split data for all 8 models.

    Methodology:
    1. Chronological Partitioning:
       - Train: Rows 0 to 79,999 (80,000 samples)
       - Validation: Rows 80,000 to 89,999 (10,000 samples)
       - Untouched Test: Rows 90,000 to 99,999 (10,000 samples)

    2. StandardScaler:
       - Fitted ONLY on training data (X_train).
       - Validation and Test sets transformed using the fitted scaler.

    3. Sequence Construction:
       - Created independently within Train, Validation, and Test partitions.
       - Never crosses any partition boundary.
       - Sequence label corresponds strictly to the final timestep.
       - Train sequences: (79991, 10, 260)
       - Validation sequences: (9991, 10, 260)
       - Test sequences: (9991, 10, 260)

    4. Untouched Test Set:
       - Remains completely untouched until final evaluation.

    Returns:
        dict containing:
            'X_train_scaled', 'y_train',
            'X_val_scaled', 'y_val',
            'X_test_scaled', 'y_test',
            'X_train_seq', 'y_train_seq',
            'X_val_seq', 'y_val_seq',
            'X_test_seq', 'y_test_seq',
            'scaler', 'feature_names'
    """
    X_df, y, df = load_raw_cleaned_data(csv_path)
    feature_names = X_df.columns.tolist()
    n_samples = len(X_df)
    assert n_samples == 100000, f"Expected 100,000 samples, got {n_samples}"

    # 1. Chronological Partition Boundaries
    train_end = 80000
    val_end = 90000

    X_train_raw = X_df.iloc[:train_end].to_numpy(dtype=np.float32)
    y_train = np.asarray(y[:train_end], dtype=np.int32)

    X_val_raw = X_df.iloc[train_end:val_end].to_numpy(dtype=np.float32)
    y_val = np.asarray(y[train_end:val_end], dtype=np.int32)

    X_test_raw = X_df.iloc[val_end:].to_numpy(dtype=np.float32)
    y_test = np.asarray(y[val_end:], dtype=np.int32)

    # 2. Scaler fitted ONLY on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    # 3. Create temporal sequences strictly within each partition
    if sequence_length > 1:
        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, sequence_length=sequence_length)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, sequence_length=sequence_length)
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, sequence_length=sequence_length)

        # Verification assertions
        assert X_train_seq.shape == (80000 - sequence_length + 1, sequence_length, 260)
        assert X_val_seq.shape == (10000 - sequence_length + 1, sequence_length, 260)
        assert X_test_seq.shape == (10000 - sequence_length + 1, sequence_length, 260)
        assert np.array_equal(y_train_seq, y_train[sequence_length - 1:])
        assert np.array_equal(y_val_seq, y_val[sequence_length - 1:])
        assert np.array_equal(y_test_seq, y_test[sequence_length - 1:])
    else:
        # Fallback single-timestep representation
        X_train_seq = X_train_scaled.reshape((len(X_train_scaled), 1, X_train_scaled.shape[1]))
        y_train_seq = y_train.copy()
        X_val_seq = X_val_scaled.reshape((len(X_val_scaled), 1, X_val_scaled.shape[1]))
        y_val_seq = y_val.copy()
        X_test_seq = X_test_scaled.reshape((len(X_test_scaled), 1, X_test_scaled.shape[1]))
        y_test_seq = y_test.copy()

    return {
        "X_train_scaled": X_train_scaled,
        "y_train": y_train,
        "X_val_scaled": X_val_scaled,
        "y_val": y_val,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "X_train_seq": X_train_seq,
        "y_train_seq": y_train_seq,
        "X_val_seq": X_val_seq,
        "y_val_seq": y_val_seq,
        "X_test_seq": X_test_seq,
        "y_test_seq": y_test_seq,
        "scaler": scaler,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    data = get_unified_split_data()
    print("Canonical Chronological Data Split Verification:")
    print(f"  Train tabular shape : {data['X_train_scaled'].shape} | Labels: {np.bincount(data['y_train'])}")
    print(f"  Val tabular shape   : {data['X_val_scaled'].shape} | Labels: {np.bincount(data['y_val'])}")
    print(f"  Test tabular shape  : {data['X_test_scaled'].shape} | Labels: {np.bincount(data['y_test'])}")
    print(f"  Train sequence shape: {data['X_train_seq'].shape} | Labels: {np.bincount(data['y_train_seq'])}")
    print(f"  Val sequence shape  : {data['X_val_seq'].shape} | Labels: {np.bincount(data['y_val_seq'])}")
    print(f"  Test sequence shape : {data['X_test_seq'].shape} | Labels: {np.bincount(data['y_test_seq'])}")
    print("  Scaler fitted ONLY on training data:", True)
    print("  All sequence labels equal final timestep:",
          np.array_equal(data['y_test_seq'], data['y_test'][9:]))

