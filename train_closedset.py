#!/usr/bin/env python3
"""
Train RFF feature extractors (closed-set)
- CIS baseline
- PIR (proposed)
- PIR-CIS (concatenated)

Usage:
    python train_closedset.py --method cis --seed 42
    python train_closedset.py --method pir --seed 42
    python train_closedset.py --method pir_cis --seed 42
"""

import numpy as np
import tensorflow as tf
import argparse
import os
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.utils import to_categorical

from data_preprocessing import LoRaPreprocessor
from models import create_feature_extractor, save_extractor
from utils import plot_training_history, plot_confusion_matrix, generate_report


def setup_gpu():
    """Configure GPU memory growth"""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f" GPU: {len(gpus)} available")
    else:
        print(" No GPU found, using CPU")


def train_closedset(config):
    """Train feature extractor in closed-set setting"""
    
    # ------------------------------------------------------------------
    # Create output directory (SORTABLE nomenclature)
    # ------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config.method}_seed{config.seed}_{timestamp}"
    
    # Base directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    extractor_dir = os.path.join(base_dir, "extractors", config.method, exp_name)
    logs_dir = os.path.join(extractor_dir, "logs")
    plots_dir = os.path.join(extractor_dir, "plots")
    
    os.makedirs(extractor_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(extractor_dir, "config.json"), "w") as f:
        json.dump(vars(config), f, indent=2)
    
    print("\n" + "=" * 70)
    print(f" TRAINING: {config.method.upper()}")
    print(f" Output: {extractor_dir}")
    print("=" * 70)
    
    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print("\n Loading data...")
    preproc = LoRaPreprocessor(SF=config.SF, BW=config.BW, Fs=config.Fs)
    
    # Training data (devices 1-30, dataset_training_aug.h5)
    X_train, y_train = preproc.prepare_dataset(
        file_path=config.train_file,
        device_range=[1, 30],
        num_packets=config.packets_per_device,
        method=config.method,
        seed=config.seed
    )
    
    # Test data (devices 1-30, dataset_seen_devices.h5)
    X_test, y_test = preproc.prepare_dataset(
        file_path=config.test_file,
        device_range=[1, 30],
        num_packets=config.test_packets,
        method=config.method,
        seed=config.seed + 1
    )
    
    # ------------------------------------------------------------------
    # Prepare labels
    # ------------------------------------------------------------------
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    
    num_classes = len(le.classes_)
    y_train_onehot = to_categorical(y_train_enc, num_classes)
    y_test_onehot = to_categorical(y_test_enc, num_classes)
    
    print(f"\n Data shape: {X_train.shape}")
    print(f"   Classes: {num_classes}")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test:  {len(X_test)} samples")
    
    # ------------------------------------------------------------------
    # Train/Val split
    # ------------------------------------------------------------------
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train_onehot,
        test_size=0.1,
        random_state=42,
        stratify=y_train_enc
    )
    
    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    print("\n Building model...")
    input_shape = X_train.shape[1:]
    model = create_feature_extractor(input_shape, num_classes)
    
    # Compile 
    model.compile(
        optimizer=RMSprop(learning_rate=config.lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config.patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(extractor_dir, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print("\n Starting training...")
    history = model.fit(
        X_train_split, y_train_split,
        batch_size=config.batch_size,
        epochs=config.epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )
    
    # ------------------------------------------------------------------
    # Evaluate on test set
    # ------------------------------------------------------------------
    print("\n Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test_onehot, verbose=0)
    print(f" Test accuracy: {test_acc:.4f}")
    
    # Get predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_test_onehot, axis=1)
    
    # ------------------------------------------------------------------
    # Save model and feature extractor
    # ------------------------------------------------------------------
    print("\n Saving models...")
    save_extractor(model, extractor_dir)
    
    # Save label encoder
    import joblib
    joblib.dump(le, os.path.join(extractor_dir, 'label_encoder.pkl'))
    
    # ------------------------------------------------------------------
    # Generate plots and report
    # ------------------------------------------------------------------
    print("\n Generating visualizations...")
    
    # Training history
    plot_training_history(history, plots_dir)
    
    # Confusion matrix
    plot_confusion_matrix(
        y_true, y_pred,
        classes=le.classes_,
        output_dir=plots_dir,
        title=f"{config.method.upper()} - Test Accuracy: {test_acc:.4f}"
    )
    
    # Full report
    generate_report(
        y_true, y_pred, y_pred_proba,
        history, le, extractor_dir,
        method=config.method,
        test_acc=test_acc
    )
    
    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f" TRAINING COMPLETED")
    print(f"   Method: {config.method}")
    print(f"   Seed: {config.seed}")
    print(f"   Test accuracy: {test_acc:.4f}")
    print(f"   Extractor: {extractor_dir}/feature_extractor.keras")
    print("=" * 70)
    
    return extractor_dir, test_acc


def main():
    parser = argparse.ArgumentParser(description='Train RFF feature extractor')
    
    # Data
    parser.add_argument('--train_file', type=str,
                       default='Dataset/Train/dataset_training_aug.h5')
    parser.add_argument('--test_file', type=str,
                       default='Dataset/Test/dataset_seen_devices.h5')
    parser.add_argument('--packets_per_device', type=int, default=1000)
    parser.add_argument('--test_packets', type=int, default=400)
    
    # Method
    parser.add_argument('--method', type=str, required=True,
                       choices=['cis', 'pir', 'pir_cis'])
    parser.add_argument('--seed', type=int, default=42)
    
    # Training
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=30)
    
    # LoRa parameters
    parser.add_argument('--SF', type=int, default=7)
    parser.add_argument('--BW', type=float, default=125e3)
    parser.add_argument('--Fs', type=float, default=1e6)
    
    args = parser.parse_args()
    
    # Setup
    setup_gpu()
    
    # Train
    extractor_dir, accuracy = train_closedset(args)
    
    print(f"\n Done! Extractor saved to: {extractor_dir}")


if __name__ == "__main__":
    main()