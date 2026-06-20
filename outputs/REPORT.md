# Laporan Analisis Hyperparameter Tuning - IMDB Sentiment Analysis

## Tanggal
Generated: 2026-06-20 17:47:13

## 1. Ringkasan Model Baseline

### Arsitektur
- **Model**: TF-IDF + Logistic Regression
- **Vectorizer**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Classifier**: Logistic Regression (L2 penalty, max_iter=1000)

### Performa Baseline
| Metrik | Nilai |
|--------|-------|
| Accuracy | 0.9061 (90.61%) |
| Precision | 0.9017 (90.17%) |
| Recall | 0.9116 (91.16%) |
| F1-Score | 0.9066 (90.66%) |

### Confusion Matrix
```
                Predicted
           Negative  Positive
Actual  +----------+----------+
Neg     |    4503  |     497  |
Pos     |     442  |    4558  |
        +----------+----------+
```

### Metrik Tambahan
- **Sensitivity (True Positive Rate)**: 0.9116
- **Specificity (True Negative Rate)**: 0.9006
- **Positive Predictive Value**: 0.9017
- **Negative Predictive Value**: 0.9106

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
- **Trials Selesai**: 1/3
- **Progress**: 33.3%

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
