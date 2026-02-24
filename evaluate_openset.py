#!/usr/bin/env python3
"""
Open-set RFFI evaluation with KNN
- Enrollment: dataset_residential.h5 (devices 31-40)
- Test: all channel scenarios
- Metrics: accuracy, ROC-AUC, EER
"""

import numpy as np
import tensorflow as tf
import argparse
import os
import json
from datetime import datetime
from sklearn.metrics import accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt

from data_preprocessing import LoRaPreprocessor
from models import OpenSetKNN, extract_embeddings, l2_norm_func
from tensorflow.keras import models


class OpenSetEvaluator:
    def __init__(self, extractor_path, method):
        """Initialize with trained feature extractor"""
        # Allow loading Lambda layers (L2 norm)
        try:
            self.extractor = models.load_model(
                extractor_path, 
                compile=False, 
                safe_mode=False,
                custom_objects={'l2_norm_func': l2_norm_func}
            )
        except TypeError:
            # Fallback for older Keras versions
            self.extractor = models.load_model(
                extractor_path, 
                compile=False, 
                custom_objects={'l2_norm_func': l2_norm_func}
            )
            
        self.preproc = LoRaPreprocessor()
        self.method = method
        self.knn = None
        
    def extract(self, signals):
        """Extract 512-d embeddings"""
        features = self.preproc.prepare_features(signals, self.method)
        return self.extractor.predict(features, verbose=0, batch_size=32)
    
    def enroll(self, signals, labels, n_neighbors=15):
        """Enroll devices with KNN"""
        embeddings = self.extract(signals)
        self.knn = OpenSetKNN(n_neighbors=n_neighbors)
        self.knn.enroll(embeddings, labels)
        return self.knn
    
    def test_classification(self, signals, true_labels):
        """Test classification accuracy"""
        embeddings = self.extract(signals)
        pred_labels = self.knn.classify(embeddings)
        return accuracy_score(true_labels.flatten(), pred_labels)
    
    def test_rogue_detection(self, legit_signals, legit_labels, 
                            rogue_signals, rogue_labels):
        """Test rogue detection with ROC curve"""
        legit_emb = self.extract(legit_signals)
        rogue_emb = self.extract(rogue_signals)
        
        # Combine
        X = np.vstack([legit_emb, rogue_emb])
        y = np.concatenate([np.zeros(len(legit_emb)), np.ones(len(rogue_emb))])
        
        # Get distances
        emb_scaled = self.knn.scaler.transform(X)
        distances, _ = self.knn.knn.kneighbors(emb_scaled)
        scores = np.mean(distances, axis=1)
        
        # ROC curve
        fpr, tpr, thresholds = roc_curve(y, scores)
        roc_auc = auc(fpr, tpr)
        
        # EER
        eer_idx = np.argmin(np.abs(fpr - (1 - tpr)))
        eer = fpr[eer_idx]
        
        return {
            'fpr': fpr, 'tpr': tpr, 'auc': roc_auc,
            'eer': eer, 'scores': scores, 'labels': y
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extractor', type=str, required=True,
                       help='Path to feature_extractor.keras')
    parser.add_argument('--method', type=str, required=True,
                       choices=['cis', 'pir', 'pir_cis'])
    parser.add_argument('--output_dir', type=str, default='classifiers')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plot', action='store_true', default=True)
    
    args = parser.parse_args()
    
    # ------------------------------------------------------------------
    # Create output directory (sortable)
    # ------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    method_name = os.path.basename(os.path.dirname(args.extractor))
    exp_name = f"{method_name}_openset_{timestamp}"
    out_dir = os.path.join(args.output_dir, args.method, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print(f" OPEN-SET EVALUATION: {args.method.upper()}")
    print(f" Output: {out_dir}")
    print("=" * 70)
    
    # ------------------------------------------------------------------
    # Initialize
    # ------------------------------------------------------------------
    evaluator = OpenSetEvaluator(args.extractor, args.method)
    preproc = LoRaPreprocessor()
    
    # ------------------------------------------------------------------
    # ENROLLMENT (devices 31-40, residential)
    # ------------------------------------------------------------------
    print("\n Enrollment...")
    enroll_signals, enroll_labels = preproc.load_h5(
        file_path='Dataset/Test/dataset_residential.h5',
        device_range=[31, 40],
        num_packets=100,
        seed=args.seed
    )
    
    knn = evaluator.enroll(enroll_signals, enroll_labels, n_neighbors=15)
    
    # Save KNN
    knn_path = os.path.join(out_dir, 'knn_classifier.pkl')
    knn.save(knn_path)
    
    # ------------------------------------------------------------------
    # TEST SCENARIOS
    # ------------------------------------------------------------------
    scenarios = {
        'A_LOS_stationary': 'Dataset/Test/channel_problem/A.h5',
        'B_LOS_stationary': 'Dataset/Test/channel_problem/B.h5',
        'C_LOS_stationary': 'Dataset/Test/channel_problem/C.h5',
        'D_NLOS_stationary': 'Dataset/Test/channel_problem/D.h5',
        'E_NLOS_stationary': 'Dataset/Test/channel_problem/E.h5',
        'F_NLOS_stationary': 'Dataset/Test/channel_problem/F.h5',
        'B_LOS_object_moving': 'Dataset/Test/channel_problem/B_walk.h5',
        'F_NLOS_object_moving': 'Dataset/Test/channel_problem/F_walk.h5',
        'LOS_mobile_office': 'Dataset/Test/channel_problem/moving_office.h5',
        'NLOS_mobile_meeting': 'Dataset/Test/channel_problem/moving_meeting_room.h5'
    }
    
    print("\n Testing robustness...")
    results = {}
    
    for name, path in scenarios.items():
        print(f"   Testing: {name:25}...", end=' ')
        signals, labels = preproc.load_h5(
            path, device_range=[31, 40],
            num_packets=50, seed=args.seed+1
        )
        acc = evaluator.test_classification(signals, labels)
        results[name] = acc
        print(f"acc={acc:.4f}")
    
    # ------------------------------------------------------------------
    # ROGUE DETECTION
    # ------------------------------------------------------------------
    print("\n Rogue detection...")
    legit_signals, legit_labels = preproc.load_h5(
        'Dataset/Test/dataset_residential.h5',
        device_range=[31, 40], num_packets=100, seed=args.seed+2
    )
    rogue_signals, rogue_labels = preproc.load_h5(
        'Dataset/Test/dataset_rogue.h5',
        device_range=[41, 45], num_packets=100, seed=args.seed+3
    )
    
    rogue_metrics = evaluator.test_rogue_detection(
        legit_signals, legit_labels,
        rogue_signals, rogue_labels
    )
    
    print(f"   ROC AUC: {rogue_metrics['auc']:.4f}")
    print(f"   EER:     {rogue_metrics['eer']:.4f}")
    
    results['rogue_auc'] = rogue_metrics['auc']
    results['rogue_eer'] = rogue_metrics['eer']
    
    # ------------------------------------------------------------------
    # CROSS-DEVICE
    # ------------------------------------------------------------------
    print("\n Cross-device...")
    
    # Unseen same model
    # Different chipset (46-50)
    chipset_signals, chipset_labels = preproc.load_h5(
        'Dataset/Test/dataset_other_device_type.h5',
        device_range=[46, 50], num_packets=50, seed=args.seed+4
    )
    chipset_acc = evaluator.test_classification(chipset_signals, chipset_labels)
    
    # Different manufacturer (56-60)
    manuf_signals, manuf_labels = preproc.load_h5(
        'Dataset/Test/dataset_other_device_type.h5',
        device_range=[56, 60], num_packets=50, seed=args.seed+5
    )
    manuf_acc = evaluator.test_classification(manuf_signals, manuf_labels)
    
    results['different_chipset'] = chipset_acc
    results['different_manufacturer'] = manuf_acc
    
    print(f"   Different chipset: {chipset_acc:.4f}")
    print(f"   Different manufacturer: {manuf_acc:.4f}")
    
    # ------------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------------
    results_file = os.path.join(out_dir, 'openset_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'method': args.method,
            'extractor': args.extractor,
            'seed': args.seed,
            'results': results,
            'rogue_metrics': {
                'auc': float(rogue_metrics['auc']),
                'eer': float(rogue_metrics['eer'])
            }
        }, f, indent=2)
    
    # ------------------------------------------------------------------
    # PLOTS
    # ------------------------------------------------------------------
    if args.plot:
        import matplotlib.pyplot as plt
        
        # Bar plot of scenarios
        plt.figure(figsize=(14, 6))
        scenarios_clean = list(scenarios.keys())
        acc_values = [results[s] for s in scenarios_clean]
        
        bars = plt.bar(range(len(scenarios_clean)), acc_values, 
                       color='steelblue', alpha=0.8)
        plt.axhline(y=np.mean(acc_values), color='red', 
                   linestyle='--', label=f'Mean: {np.mean(acc_values):.4f}')
        
        plt.xlabel('Scenario')
        plt.ylabel('Accuracy')
        plt.title(f'Open-set Robustness - {args.method.upper()}')
        plt.xticks(range(len(scenarios_clean)), 
                  [s[:10] for s in scenarios_clean], rotation=45, ha='right')
        plt.ylim([0, 1.05])
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'robustness_barplot.png'), dpi=150)
        plt.close()
        
        # ROC curve
        plt.figure(figsize=(8, 8))
        plt.plot(rogue_metrics['fpr'], rogue_metrics['tpr'],
                linewidth=3, label=f'ROC (AUC = {rogue_metrics["auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Random')
        plt.scatter([rogue_metrics['eer']], [1 - rogue_metrics['eer']], 
                   color='red', s=100, zorder=5, label=f'EER = {rogue_metrics["eer"]:.3f}')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Rogue Detection - {args.method.upper()}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'rogue_roc.png'), dpi=150)
        plt.close()
    
    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(" OPEN-SET EVALUATION COMPLETED")
    print(f"   Method: {args.method}")
    print(f"   Mean accuracy: {np.mean([results[s] for s in scenarios.keys()]):.4f}")
    print(f"   ROC AUC: {rogue_metrics['auc']:.4f}")
    print(f"   EER: {rogue_metrics['eer']:.4f}")
    print(f"   Results: {results_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()