"""
Utility functions for training and evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import json
from datetime import datetime


def plot_training_history(history, output_dir):
    """Plot training history with accuracy and loss"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    if 'val_accuracy' in history.history:
        axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    if 'val_loss' in history.history:
        axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()
    
    # Also save raw history
    np.save(os.path.join(output_dir, 'history.npy'), history.history)


def plot_confusion_matrix(y_true, y_pred, classes, output_dir, 
                         normalize=True, title='Confusion Matrix'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)
        fmt = '.2f'
        vmax = 1.0
    else:
        fmt = 'd'
        vmax = cm.max()
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                vmin=0, vmax=vmax, square=True,
                linewidths=0.5, cbar_kws={'shrink': 0.8})
    
    plt.title(title, fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    fname = 'confusion_matrix_norm.png' if normalize else 'confusion_matrix_raw.png'
    plt.savefig(os.path.join(output_dir, fname), dpi=150)
    plt.close()
    
    # Save raw CM
    np.save(os.path.join(output_dir, 'confusion_matrix.npy'), cm)
    
    return cm


def generate_report(y_true, y_pred, y_pred_proba, history, 
                   label_encoder, output_dir, method='', test_acc=0):
    """Generate comprehensive evaluation report"""
    
    # Classification report
    report = classification_report(
        y_true, y_pred,
        target_names=label_encoder.classes_.astype(str),
        output_dict=True
    )
    
    # Save as JSON
    with open(os.path.join(output_dir, 'classification_report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    
    # Text report
    report_file = os.path.join(output_dir, 'evaluation_report.txt')
    
    with open(report_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write(f"RFFI CLOSED-SET EVALUATION - {method.upper()}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Method: {method}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        
        f.write("CLASSIFICATION REPORT\n")
        f.write("-" * 60 + "\n")
        
        # Per-class metrics
        f.write(f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<12}\n")
        f.write("-" * 60 + "\n")
        
        for cls in label_encoder.classes_:
            cls_str = str(cls)
            if cls_str in report:
                f.write(f"{cls_str:<10} {report[cls_str]['precision']:<12.4f} ")
                f.write(f"{report[cls_str]['recall']:<12.4f} {report[cls_str]['f1-score']:<12.4f} ")
                f.write(f"{report[cls_str]['support']:<12}\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write(f"{'Macro Avg':<10} {report['macro avg']['precision']:<12.4f} ")
        f.write(f"{report['macro avg']['recall']:<12.4f} {report['macro avg']['f1-score']:<12.4f} ")
        f.write(f"{report['macro avg']['support']:<12}\n")
        
        f.write(f"{'Weighted Avg':<10} {report['weighted avg']['precision']:<12.4f} ")
        f.write(f"{report['weighted avg']['recall']:<12.4f} {report['weighted avg']['f1-score']:<12.4f} ")
        f.write(f"{report['weighted avg']['support']:<12}\n")
    
    print(f" Report saved: {report_file}")
    
    return report