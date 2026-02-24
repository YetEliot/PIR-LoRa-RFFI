"""
Models for RFFI: CNN feature extractor + KNN classifier
"""

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import joblib


# ----------------------------------------------------------------------
# Feature Extractor
# ----------------------------------------------------------------------
def resblock(x, kernelsize, filters, first_layer=False):
    """Residual block"""
    if first_layer:
        fx = layers.Conv2D(filters, kernelsize, padding='same')(x)
        fx = layers.BatchNormalization()(fx)
        fx = layers.ReLU()(fx)
        
        fx = layers.Conv2D(filters, kernelsize, padding='same')(fx)
        fx = layers.BatchNormalization()(fx)
        
        x = layers.Conv2D(filters, 1, padding='same')(x)
        
        out = layers.Add()([x, fx])
        out = layers.ReLU()(out)
    else:
        fx = layers.Conv2D(filters, kernelsize, padding='same')(x)
        fx = layers.BatchNormalization()(fx)
        fx = layers.ReLU()(fx)
        
        fx = layers.Conv2D(filters, kernelsize, padding='same')(fx)
        fx = layers.BatchNormalization()(fx)
        
        out = layers.Add()([x, fx])
        out = layers.ReLU()(out)
    
    return out


def l2_norm_func(x):
    """L2 normalization function for Lambda layer (serialization-safe)"""
    from tensorflow.keras import backend as K
    return K.l2_normalize(x, axis=1)


def create_feature_extractor(input_shape: Tuple, num_classes: int) -> tf.keras.Model:
    """
    Create CNN feature extractor with classification head
    - Input: (H, W, C) with C=1 for CIS/PIR, C=2 for PIR-CIS
    - Output: features (512-d L2 normalized) + softmax predictions
    """
    inputs = layers.Input(shape=input_shape)
    
    # First conv layer
    x = layers.Conv2D(32, 7, strides=2, activation='relu', padding='same')(inputs)
    
    # Residual blocks
    x = resblock(x, 3, 32)
    x = resblock(x, 3, 32)
    
    x = resblock(x, 3, 64, first_layer=True)
    x = resblock(x, 3, 64)
    
    x = layers.AveragePooling2D(pool_size=2)(x)
    
    x = layers.Flatten()(x)
    
    # Feature embedding (512-d, L2 normalized)
    features = layers.Dense(512)(x)
    # Use named function for serialization safety
    features = layers.Lambda(l2_norm_func, 
                            output_shape=(512,),
                            name='feature_layer')(features)
    
    # Classification head
    outputs = layers.Dense(num_classes, activation='softmax')(features)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    
    return model


def extract_embeddings(model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
    """Extract L2-normalized 512-d embeddings from feature layer"""
    feature_extractor = models.Model(
        inputs=model.input,
        outputs=model.get_layer('feature_layer').output
    )
    return feature_extractor.predict(X, verbose=0, batch_size=32)


# ----------------------------------------------------------------------
# Open-set KNN Classifier
# ----------------------------------------------------------------------
class OpenSetKNN:
    """KNN classifier for open-set RFFI"""
    
    def __init__(self, n_neighbors=15, metric='euclidean'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.knn = None
        self.scaler = StandardScaler()
        self.device_ids = None
        
    def enroll(self, embeddings: np.ndarray, labels: np.ndarray):
        """
        Enroll devices: store embeddings + train KNN
        """
        print(f"\n Enrollment: {len(embeddings)} samples, {len(np.unique(labels))} devices")
        
        # Standardize embeddings
        embeddings_scaled = self.scaler.fit_transform(embeddings)
        
        # Train KNN
        self.knn = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            weights='distance'
        )
        self.knn.fit(embeddings_scaled, labels.flatten())
        self.device_ids = np.unique(labels)
        
        return len(embeddings)
    
    def classify(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict device labels"""
        if self.knn is None:
            raise ValueError("Must enroll first!")
        embeddings_scaled = self.scaler.transform(embeddings)
        return self.knn.predict(embeddings_scaled)
    
    def detect_rogue(self, embeddings: np.ndarray, threshold: float) -> np.ndarray:
        """Rogue detection: True if distance > threshold"""
        if self.knn is None:
            raise ValueError("Must enroll first!")
            
        embeddings_scaled = self.scaler.transform(embeddings)
        distances, _ = self.knn.kneighbors(embeddings_scaled)
        avg_distances = np.mean(distances, axis=1)
        return avg_distances > threshold
    
    def save(self, path: str):
        """Save KNN classifier and scaler"""
        joblib.dump({
            'knn': self.knn,
            'scaler': self.scaler,
            'device_ids': self.device_ids,
            'n_neighbors': self.n_neighbors,
            'metric': self.metric
        }, path)
        print(f" KNN saved: {path}")
    
    @classmethod
    def load(cls, path: str):
        """Load KNN classifier"""
        data = joblib.load(path)
        knn = cls(data['n_neighbors'], data['metric'])
        knn.knn = data['knn']
        knn.scaler = data['scaler']
        knn.device_ids = data['device_ids']
        return knn


# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------
def save_extractor(model: tf.keras.Model, path: str):
    """Save feature extractor with proper format"""
    # Save full model
    model.save(f"{path}/full_model.keras")
    
    # Save feature extractor only
    feature_extractor = models.Model(
        inputs=model.input,
        outputs=model.get_layer('feature_layer').output
    )
    feature_extractor.save(f"{path}/feature_extractor.keras")
    
    # Save as H5 for compatibility
    model.save(f"{path}/full_model.h5")
    feature_extractor.save(f"{path}/feature_extractor.h5")
    
    print(f" Extractor saved: {path}")
    return feature_extractor