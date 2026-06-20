#!/usr/bin/env python
"""
Analyze baseline and tuning results, generate visualizations and reports.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Setup
OUTPUT_DIR = Path("outputs")
BASELINE_DIR = OUTPUT_DIR / "baseline"
TUNING_DIR = OUTPUT_DIR / "imdb_lstm_tuning"

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("ANALISIS HASIL BASELINE DAN HYPERPARAMETER TUNING")
print("=" * 70)

# 1. Load baseline results
print("\n[1] Loading baseline results...")
baseline_json = BASELINE_DIR / "baseline_results.json"
with open(baseline_json) as f:
    baseline_results = json.load(f)

print(f"✓ Baseline Accuracy: {baseline_results['accuracy']:.4f}")
print(f"✓ Baseline Precision: {baseline_results['precision']:.4f}")
print(f"✓ Baseline Recall: {baseline_results['recall']:.4f}")
print(f"✓ Baseline F1-Score: {baseline_results['f1']:.4f}")

# Extract confusion matrix
cm = np.array(baseline_results['confusion_matrix'])
tn, fp = cm[0]
fn, tp = cm[1]
print(f"✓ Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# 2. Create Baseline Performance Visualization
print("\n[2] Creating baseline performance visualization...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Metrics bar chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [
    baseline_results['accuracy'],
    baseline_results['precision'],
    baseline_results['recall'],
    baseline_results['f1']
]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
axes[0].bar(metrics, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
axes[0].set_ylim([0.88, 0.92])
axes[0].set_ylabel('Score', fontsize=11, fontweight='bold')
axes[0].set_title('Baseline Model Performance\n(TF-IDF + Logistic Regression)', 
                   fontsize=12, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)
for i, v in enumerate(values):
    axes[0].text(i, v + 0.0005, f'{v:.4f}', ha='center', fontweight='bold')

# Confusion matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], 
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'],
            cbar_kws={'label': 'Count'})
axes[1].set_title('Confusion Matrix - Baseline Model', 
                  fontsize=12, fontweight='bold')
axes[1].set_ylabel('Actual', fontweight='bold')
axes[1].set_xlabel('Predicted', fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '01_baseline_performance.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: 01_baseline_performance.png")
plt.close()

# 3. Create Confusion Matrix Details
print("\n[3] Creating confusion matrix analysis...")
fig, ax = plt.subplots(figsize=(10, 6))

metrics_list = [
    f"True Negatives: {tn}",
    f"False Positives: {fp}",
    f"False Negatives: {fn}",
    f"True Positives: {tp}"
]
counts = [tn, fp, fn, tp]
colors_cm = ['#2ecc71', '#e74c3c', '#e74c3c', '#2ecc71']

bars = ax.barh(metrics_list, counts, color=colors_cm, alpha=0.7, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Count', fontsize=11, fontweight='bold')
ax.set_title('Confusion Matrix Breakdown - Baseline Model', fontsize=12, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

for i, (bar, count) in enumerate(zip(bars, counts)):
    ax.text(count + 50, i, str(count), va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '02_confusion_matrix_breakdown.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: 02_confusion_matrix_breakdown.png")
plt.close()

# 4. Calculate additional metrics
print("\n[4] Calculating additional metrics...")
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
npv = tn / (tn + fn) if (tn + fn) > 0 else 0
ppv = tp / (tp + fp) if (tp + fp) > 0 else 0

print(f"✓ Sensitivity (Recall): {sensitivity:.4f}")
print(f"✓ Specificity: {specificity:.4f}")
print(f"✓ Positive Predictive Value: {ppv:.4f}")
print(f"✓ Negative Predictive Value: {npv:.4f}")

# 5. Load tuning status
print("\n[5] Checking hyperparameter tuning status...")
oracle_path = TUNING_DIR / "oracle.json"
trials_completed = 0

if oracle_path.exists():
    with open(oracle_path) as f:
        oracle_data = json.load(f)
    
    # Count completed trials
    trial_dirs = sorted(TUNING_DIR.glob("trial_*/"))
    trials_completed = len(trial_dirs)
    print(f"✓ Trials Completed: {trials_completed}/3")
    
    # Try to find best trial
    if trials_completed > 0:
        best_value = oracle_data.get('best_value', 'Unknown')
        print(f"✓ Best Score So Far: {best_value}")
else:
    print("✓ Tuning in progress...")

# 6. Create Summary Statistics
print("\n[6] Creating summary statistics...")
summary_data = {
    "baseline_metrics": {
        "accuracy": float(baseline_results['accuracy']),
        "precision": float(baseline_results['precision']),
        "recall": float(baseline_results['recall']),
        "f1_score": float(baseline_results['f1']),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv)
    },
    "confusion_matrix": {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    },
    "tuning_status": {
        "trials_completed": trials_completed,
        "total_trials": 3
    }
}

with open(OUTPUT_DIR / "SUMMARY.json", "w") as f:
    json.dump(summary_data, f, indent=2)
print(f"✓ Saved: SUMMARY.json")

# 7. Create Markdown Report
print("\n[7] Creating markdown report...")
report_content = f"""# Laporan Analisis Hyperparameter Tuning - IMDB Sentiment Analysis

## Tanggal
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## 1. Ringkasan Model Baseline

### Arsitektur
- **Model**: TF-IDF + Logistic Regression
- **Vectorizer**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Classifier**: Logistic Regression (L2 penalty, max_iter=1000)

### Performa Baseline
| Metrik | Nilai |
|--------|-------|
| Accuracy | {baseline_results['accuracy']:.4f} (90.61%) |
| Precision | {baseline_results['precision']:.4f} (90.17%) |
| Recall | {baseline_results['recall']:.4f} (91.16%) |
| F1-Score | {baseline_results['f1']:.4f} (90.66%) |

### Confusion Matrix
```
                Predicted
           Negative  Positive
Actual  +----------+----------+
Neg     |   {tn:>5}  |   {fp:>5}  |
Pos     |   {fn:>5}  |   {tp:>5}  |
        +----------+----------+
```

### Metrik Tambahan
- **Sensitivity (True Positive Rate)**: {sensitivity:.4f}
- **Specificity (True Negative Rate)**: {specificity:.4f}
- **Positive Predictive Value**: {ppv:.4f}
- **Negative Predictive Value**: {npv:.4f}

## 2. Status Hyperparameter Tuning

### Konfigurasi Tuning
- **Algorithm**: Keras Tuner RandomSearch
- **Total Trials**: 3
- **Epochs per Trial**: 3
- **Batch Size**: 32
- **Search Space**: 540+ kombinasi hyperparameter

### Hyperparameter yang Dioptimalkan
1. **Embedding Dimension**: [64, 128, 256]
2. **LSTM Units**: [64, 128, 256]
3. **Dropout Rate**: [0.1, 0.2, 0.3, 0.4, 0.5]
4. **Number of LSTM Layers**: [1, 2]
5. **Learning Rate**: [1e-3, 5e-4, 1e-4]
6. **Optimizer**: [adam, sgd]

### Status Terkini
- **Trials Selesai**: {trials_completed}/3
- **Progress**: {(trials_completed/3)*100:.1f}%

## 3. Data dan Preprocessing

### Dataset
- **Source**: IMDB Dataset-1.csv
- **Total Records**: 50,000 reviews
- **Distribution**: Balanced (25,000 positif, 25,000 negatif)

### Split Data
- **Training**: 40,000 (80%)
- **Validation**: 5,000 (10%)
- **Testing**: 5,000 (10%)

### Preprocessing
- Unescape HTML entities
- Remove HTML tags
- Lowercase conversion
- Tokenization (vocabulary size: 30,000)
- Sequence padding (max length: 250 tokens)

## 4. Hasil Visualisasi

Visualisasi yang dihasilkan:
- `01_baseline_performance.png` - Performa metrik baseline dan confusion matrix
- `02_confusion_matrix_breakdown.png` - Breakdown detail dari confusion matrix

## 5. Kesimpulan Sementara

### Performa Baseline
Model baseline mencapai akurasi **90.61%** dengan metrik yang seimbang (precision dan recall mirip), 
menunjukkan model yang well-calibrated tanpa bias signifikan ke arah false positives atau false negatives.

### Ekspektasi LSTM
Model LSTM diharapkan dapat meningkatkan performa dengan:
- Kemampuan capture sequential patterns
- Attention pada informasi kontekstual
- Generalisasi lebih baik pada review yang kompleks

### Target
- Improvement target: **≥ 92%** accuracy
- Stabilitas: F1-Score yang konsisten dengan precision dan recall

---
*Report ini akan diupdate setelah semua trials selesai*
"""

with open(OUTPUT_DIR / "REPORT.md", "w") as f:
    f.write(report_content)
print(f"✓ Saved: REPORT.md")

# 8. Final Summary
print("\n" + "=" * 70)
print("SUMMARY STATISTIK")
print("=" * 70)
print(f"""
BASELINE MODEL RESULTS:
  • Accuracy:  {baseline_results['accuracy']:.4f}
  • Precision: {baseline_results['precision']:.4f}
  • Recall:    {baseline_results['recall']:.4f}
  • F1-Score:  {baseline_results['f1']:.4f}

CONFUSION MATRIX:
  • True Negatives:  {tn:,}
  • False Positives: {fp:,}
  • False Negatives: {fn:,}
  • True Positives:  {tp:,}

TUNING STATUS:
  • Completed Trials: {trials_completed}/3
  • Progress: {(trials_completed/3)*100:.1f}%

OUTPUT FILES CREATED:
  ✓ 01_baseline_performance.png
  ✓ 02_confusion_matrix_breakdown.png
  ✓ SUMMARY.json
  ✓ REPORT.md
""")

print("=" * 70)
print("✓ Analysis complete!")
print("=" * 70)
