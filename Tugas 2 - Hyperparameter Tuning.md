# Laporan Tugas 2: Hyperparameter Tuning untuk Analisis Sentimen Berbasis Data Teks

* **Mata Kuliah:** Deep Learning
* **Dosen Pengampu:** Ahmad Fathan Hidayatullah, Ph.D.
* **Institusi:** Program Studi Magister Informatika, Universitas Islam Indonesia
* **Penulis:** Mahasiswa Magister Informatika

---

## 1. Pendahuluan
Analisis sentimen pada data teks merupakan salah satu aplikasi paling umum dalam pemrosesan bahasa alami (*Natural Language Processing* / NLP). Pemodelan sekuensial menggunakan *Recurrent Neural Networks* (RNN) beserta variannya seperti *Long Short-Term Memory* (LSTM) dan *Gated Recurrent Unit* (GRU) telah menjadi standar industri sebelum era Transformer. Namun, performa model-model ini sangat bergantung pada pemilihan kombinasi hyperparameter yang tepat.

Laporan ini menyajikan eksperimen hyperparameter tuning secara sistematis menggunakan pustaka **Optuna** pada tiga arsitektur model sekuensial (SimpleRNN, LSTM, dan GRU) untuk mengklasifikasikan sentimen positif atau negatif dari ulasan film pada dataset IMDB. Eksperimen dijalankan dengan adil (*fair*) menggunakan subset data yang sama, jumlah trial yang seimbang (20 trials per arsitektur), dan protokol evaluasi yang ketat menggunakan data validasi terpisah untuk menghindari kebocoran informasi (*data leakage*).

---

## 2. Deskripsi Dataset
Dataset yang digunakan dalam eksperimen ini adalah **IMDB Dataset of 50K Movie Reviews**, sebuah dataset publik populer yang banyak digunakan untuk penanda aras (*benchmarking*) algoritma klasifikasi teks.
* **Jumlah Data Total:** 50,000 ulasan (*reviews*).
* **Distribusi Kelas:** Seimbang secara sempurna, yaitu 25,000 ulasan positif (`positive`) dan 25,000 ulasan negatif (`negative`).
* **Skenario Eksperimen CPU:** Mengingat keterbatasan komputasi pada CPU, kami mengambil subset representatif sebanyak **10,000 ulasan** secara acak dengan mempertahankan stratifikasi kelas (*stratified sampling*). 
* **Pembagian Dataset:**
  * **Data Pelatihan (Train Set):** 8,000 ulasan (80%) - digunakan untuk melatih bobot model.
  * **Data Validasi (Val Set):** 1,000 ulasan (10%) - digunakan untuk proses hyperparameter tuning (Optuna objective).
  * **Data Pengujian (Test Set):** 1,000 ulasan (10%) - disimpan rapat dan hanya digunakan untuk evaluasi akhir model terbaik.
* **Karakteristik Teks:** Ulasan terdiri dari teks berbahasa Inggris dengan rata-rata panjang kata yang cukup bervariasi, serta mengandung tag HTML mentah seperti `<br />`.

---

## 3. Preprocessing Data
Langkah pembersihan teks (*text preprocessing*) sangat krusial untuk meminimalkan derau (*noise*) pada model. Protokol preprocessing yang diimplementasikan mencakup:
1. **Pembersihan Tag HTML:** Menghapus tag `<br />` atau `<br>` dan menggantinya dengan spasi menggunakan ekspresi reguler.
2. **Standardisasi Huruf:** Mengubah seluruh teks menjadi huruf kecil (*lowercasing*) agar kata seperti "Excellent" dan "excellent" dihitung sebagai token yang sama.
3. **Penghapusan Tanda Baca:** Menghapus tanda baca menggunakan pemetaan karakter standar untuk mengurangi jumlah kosakata unik yang tidak informatif.
4. **Penghapusan Spasi Ganda:** Menghapus spasi berlebih untuk konsistensi tokenisasi.
5. **Tokenisasi dan Vektorisasi:** Menggunakan layer `TextVectorization` Keras dengan parameter:
   * **Kosakata Maksimal (`max_tokens`):** 10,000 kata paling sering muncul.
   * **Panjang Urutan Maksimal (`max_sequence_length`):** 150 kata per ulasan. Ulasan yang lebih pendek akan ditambahkan bantalan (*padded* dengan nilai 0), sedangkan ulasan yang lebih panjang akan dipotong (*truncated*).

---

## 4. Arsitektur Model
Model klasifikasi sentimen dibangun secara modular menggunakan pustaka TensorFlow/Keras dengan urutan layer sebagai berikut:
1. **Embedding Layer:** Berfungsi memetakan indeks kata (integer) ke dalam representasi vektor padat berdimensi 128 (`embedding_dim=128`).
2. **Recurrent Layer (RNN/LSTM/GRU):** Layer inti pemrosesan sekuensial yang diuji secara bergantian:
   * **SimpleRNN:** Menggunakan sambungan balik dasar dengan satu matriks bobot tersembunyi.
   * **LSTM:** Memiliki struktur *cell state* dan tiga pintu gerbang (*forget, input, output gate*) untuk mempertahankan memori jangka panjang.
   * **GRU:** Menyederhanakan LSTM dengan menggabungkan *cell state* dan *hidden state*, serta hanya menggunakan dua pintu gerbang (*reset, update gate*).
3. **Dense Output Layer:** Layer linear berdimensi 1 dengan fungsi aktivasi **Sigmoid** yang menghasilkan nilai probabilitas sentimen positif di rentang [0, 1].

Bagian embedding layer dipasangkan dengan unit dense berdimensi output biner. Optimasi model dilakukan menggunakan optimizer **Adam** dengan fungsi kerugian **Binary Crossentropy** (karena klasifikasi biner).

---

## 5. Skenario Hyperparameter Tuning
Eksperimen dirancang untuk mencari kombinasi hyperparameter terbaik secara otomatis menggunakan **Optuna** dengan algoritma *Tree-structured Parzen Estimator* (TPE).
* **Hyperparameter yang Diuji (Search Space):**
  * **Learning Rate ($lr$):** $[10^{-4}, 10^{-2}]$ dengan distribusi logaritmik (`suggest_float(..., log=True)`).
  * **Hidden Units (Jumlah unit tersembunyi pada layer RNN/LSTM/GRU):** Pilihan kategorikal dari $\{32, 64, 128\}$.
  * **Dropout Rate (Regulasi untuk mencegah overfitting):** $[0.1, 0.5]$ dengan distribusi linear.
  * **Batch Size (Ukuran batch untuk pembaruan bobot):** Pilihan kategorikal dari $\{32, 64\}$.
* **Anggaran Eksperimen:**
  * **Jumlah Trial:** 20 trials untuk setiap arsitektur model (total 60 trials).
  * **Epoch per Trial:** Setiap kombinasi dilatih selama 5 epochs pada data latihan, dan performa dinilai berdasarkan akurasi pada data validasi.
* **Seed Reproduksibilitas:** Mengunci random seed sebesar `42` pada Python, NumPy, dan TensorFlow untuk memastikan hasil tuning dapat direproduksi dengan tepat.
* **Keamanan Memori:** Memanggil `keras.backend.clear_session()` pada awal setiap trial untuk mencegah kebocoran memori RAM akibat pembuatan model baru secara terus-menerus.

---

## 6. Hasil Evaluasi

### 6.1. Ringkasan Hasil Hyperparameter Tuning (Semua Trial)
Berikut adalah daftar lengkap 60 trial yang dijalankan untuk model SimpleRNN, LSTM, dan GRU, diurutkan dari nilai akurasi validasi terbaik untuk masing-masing model.

#### Tabel 2. Hasil Eksperimen Hyperparameter Tuning (60 Trials)

| No | Model | Learning Rate | Batch Size | Hidden Units | Accuracy (Val Accuracy) | Precision | Recall | F1-Score |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 1 | SimpleRNN | 0.000194 | 64 | 64 | 0.7680 | - | - | - |
| 2 | SimpleRNN | 0.000104 | 64 | 64 | 0.7340 | - | - | - |
| 3 | SimpleRNN | 0.000173 | 64 | 64 | 0.7250 | - | - | - |
| 4 | SimpleRNN | 0.000108 | 64 | 64 | 0.7170 | - | - | - |
| 5 | SimpleRNN | 0.000179 | 64 | 64 | 0.6650 | - | - | - |
| 6 | SimpleRNN | 0.000336 | 32 | 64 | 0.6620 | - | - | - |
| 7 | SimpleRNN | 0.000251 | 32 | 128 | 0.5880 | - | - | - |
| 8 | SimpleRNN | 0.006135 | 32 | 32 | 0.5470 | - | - | - |
| 9 | SimpleRNN | 0.005099 | 32 | 128 | 0.5440 | - | - | - |
| 10 | SimpleRNN | 0.000825 | 32 | 64 | 0.5340 | - | - | - |
| 11 | SimpleRNN | 0.001650 | 32 | 32 | 0.5270 | - | - | - |
| 12 | SimpleRNN | 0.001610 | 64 | 32 | 0.5190 | - | - | - |
| 13 | SimpleRNN | 0.000100 | 64 | 64 | 0.5170 | - | - | - |
| 14 | SimpleRNN | 0.000198 | 64 | 64 | 0.5100 | - | - | - |
| 15 | SimpleRNN | 0.005953 | 64 | 128 | 0.5090 | - | - | - |
| 16 | SimpleRNN | 0.006441 | 32 | 32 | 0.4980 | - | - | - |
| 17 | SimpleRNN | 0.000111 | 64 | 64 | 0.4970 | - | - | - |
| 18 | SimpleRNN | 0.000376 | 64 | 128 | 0.4920 | - | - | - |
| 19 | SimpleRNN | 0.000619 | 32 | 64 | 0.4870 | - | - | - |
| 20 | SimpleRNN | 0.000647 | 64 | 64 | 0.4870 | - | - | - |
| 21 | LSTM | 0.000178 | 32 | 32 | 0.8090 | - | - | - |
| 22 | LSTM | 0.001726 | 64 | 64 | 0.8070 | - | - | - |
| 23 | LSTM | 0.000694 | 64 | 32 | 0.8010 | - | - | - |
| 24 | LSTM | 0.000203 | 32 | 32 | 0.7980 | - | - | - |
| 25 | LSTM | 0.000306 | 32 | 32 | 0.7930 | - | - | - |
| 26 | LSTM | 0.000127 | 32 | 128 | 0.7930 | - | - | - |
| 27 | LSTM | 0.000110 | 32 | 64 | 0.7870 | - | - | - |
| 28 | LSTM | 0.006900 | 32 | 64 | 0.7830 | - | - | - |
| 29 | LSTM | 0.001150 | 64 | 64 | 0.7790 | - | - | - |
| 30 | LSTM | 0.009663 | 64 | 64 | 0.7670 | - | - | - |
| 31 | LSTM | 0.000665 | 32 | 32 | 0.7660 | - | - | - |
| 32 | LSTM | 0.001016 | 64 | 128 | 0.7630 | - | - | - |
| 33 | LSTM | 0.003670 | 32 | 32 | 0.7620 | - | - | - |
| 34 | LSTM | 0.002658 | 32 | 64 | 0.7570 | - | - | - |
| 35 | LSTM | 0.004939 | 64 | 32 | 0.7500 | - | - | - |
| 36 | LSTM | 0.000284 | 32 | 128 | 0.7480 | - | - | - |
| 37 | LSTM | 0.001504 | 64 | 64 | 0.7410 | - | - | - |
| 38 | LSTM | 0.000683 | 64 | 64 | 0.7250 | - | - | - |
| 39 | LSTM | 0.001857 | 64 | 32 | 0.6190 | - | - | - |
| 40 | LSTM | 0.000324 | 64 | 128 | 0.5930 | - | - | - |
| 41 | GRU | 0.000159 | 32 | 128 | 0.8130 | - | - | - |
| 42 | GRU | 0.000212 | 32 | 128 | 0.8120 | - | - | - |
| 43 | GRU | 0.000105 | 32 | 128 | 0.8050 | - | - | - |
| 44 | GRU | 0.000594 | 64 | 128 | 0.8020 | - | - | - |
| 45 | GRU | 0.002536 | 32 | 128 | 0.7950 | - | - | - |
| 46 | GRU | 0.000104 | 32 | 128 | 0.7910 | - | - | - |
| 47 | GRU | 0.000753 | 64 | 64 | 0.7900 | - | - | - |
| 48 | GRU | 0.000577 | 32 | 64 | 0.7870 | - | - | - |
| 49 | GRU | 0.000293 | 32 | 128 | 0.7860 | - | - | - |
| 50 | GRU | 0.000270 | 64 | 128 | 0.7830 | - | - | - |
| 51 | GRU | 0.000895 | 64 | 32 | 0.7780 | - | - | - |
| 52 | GRU | 0.001999 | 64 | 128 | 0.7780 | - | - | - |
| 53 | GRU | 0.000825 | 64 | 32 | 0.7730 | - | - | - |
| 54 | GRU | 0.000207 | 32 | 128 | 0.7670 | - | - | - |
| 55 | GRU | 0.001846 | 32 | 64 | 0.7650 | - | - | - |
| 56 | GRU | 0.000448 | 32 | 64 | 0.7630 | - | - | - |
| 57 | GRU | 0.009875 | 32 | 128 | 0.7530 | - | - | - |
| 58 | GRU | 0.000160 | 64 | 32 | 0.7160 | - | - | - |
| 59 | GRU | 0.000306 | 64 | 128 | 0.7070 | - | - | - |
| 60 | GRU | 0.000106 | 32 | 32 | 0.6700 | - | - | - |

*Catatan: Kolom Precision, Recall, dan F1-Score bertanda "-" karena metrik tersebut hanya dihitung secara komprehensif pada evaluasi akhir model terbaik di data test.*

### 6.2. Evaluasi Model Terbaik pada Data Test
Setelah menemukan parameter terbaik dari 20 trial Optuna untuk masing-masing arsitektur, kami melatih model final dari awal selama maksimal 8 epochs dengan mekanisme *Early Stopping* (patience=2) untuk mengembalikan bobot terbaik berdasarkan validation loss terendah. Model final kemudian dievaluasi menggunakan data uji (*test set*) yang belum pernah dilihat sebelumnya.

#### Tabel 3. Perbandingan Performa Akhir Model Terbaik pada Data Test

| Model | Learning Rate | Batch Size | Hidden Units | Dropout Rate | Tuning Val Acc | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| **RNN** | 0.000194 | 64 | 64 | 0.415 | 0.7680 | 0.7930 | 0.8478 | 0.7183 | 0.7777 |
| **LSTM** | 0.000178 | 32 | 32 | 0.408 | 0.8090 | 0.8080 | 0.8237 | 0.7877 | 0.8053 |
| **GRU** | 0.000159 | 32 | 128 | 0.168 | 0.8130 | 0.8270 | 0.7868 | 0.9008 | 0.8400 |

---

## 7. Analisis dan Pembahasan

### 7.1. Analisis Performa Arsitektur Model
1. **SimpleRNN (Test Accuracy: 0.7930):**
   SimpleRNN menghasilkan akurasi terendah di antara ketiga model. Hal ini disebabkan oleh kelemahan bawaan SimpleRNN berupa *vanishing gradient* ketika memproses urutan teks yang panjang (dalam kasus ini 150 token). Selama proses pelatihan, RNN kesulitan mengaitkan informasi dari kata-kata awal ulasan dengan klasifikasi akhir di akhir ulasan. Meskipun demikian, SimpleRNN menunjukkan nilai *precision* tertinggi (**0.8478**), yang berarti model ini sangat selektif dan hati-hati dalam memprediksi kelas positif (sedikit menghasilkan *false positive*).
   
2. **LSTM (Test Accuracy: 0.8080):**
   LSTM memberikan performa yang lebih seimbang dengan akurasi **0.8080** and F1-score **0.8053**. Kehadiran struktur *cell state* dan mekanisme gerbang (*forget gate* dan *input gate*) terbukti sukses mengatasi *vanishing gradient*, memungkinkan model untuk mempertahankan memori jangka panjang dengan baik sepanjang 150 token ulasan.

3. **GRU (Test Accuracy: 0.8270):**
   GRU mencapai performa keseluruhan terbaik dengan akurasi tertinggi sebesar **0.8270** dan F1-score sebesar **0.8400**. Yang paling menonjol dari GRU adalah tingkat sensitivitasnya (*recall*) yang sangat tinggi yaitu **0.9008**, yang berarti model ini berhasil mendeteksi hampir 90% ulasan positif yang ada di dataset. Desain GRU yang lebih ringkas dibanding LSTM (hanya memiliki 2 gerbang dan tanpa *cell state* terpisah) membuatnya lebih efisien untuk dilatih pada dataset berukuran sedang (10,000 ulasan) tanpa mudah terjebak *overfitting*.

### 7.2. Analisis Pengaruh Hyperparameter
1. **Learning Rate ($lr$):**
   Ketiga model terbaik memilih *learning rate* yang relatif kecil di kisaran $0.00015$ hingga $0.00020$. Dari data mentah trials, didapati bahwa percobaan dengan $lr$ yang tinggi ($> 0.005$) sering kali gagal konvergen dan menghasilkan akurasi validasi di sekitar $0.50$ (setara dengan tebakan acak). Hal ini membuktikan bahwa pembelajaran yang lambat namun stabil sangat penting bagi model recurrent pada data teks.
   
2. **Hidden Units (Kapasitas Model):**
   * **GRU** memilih kapasitas terbesar yaitu **128 unit**. Kapasitas yang besar dikombinasikan dengan dropout rendah memungkinkannya mengekstrak fitur teks yang lebih kompleks tanpa mengalami overfitting yang parah.
   * **SimpleRNN** menggunakan **64 unit** sebagai titik seimbang sebelum model terlalu kompleks dan mengalami kegagalan gradien.
   * **LSTM** memilih **32 unit** saja. Pilihan unit kecil ini dikombinasikan dengan dropout tinggi (~0.41) terbukti menjadi strategi regulasi terbaik untuk mencegah LSTM menghafal derau teks.

3. **Dropout Rate:**
   Model GRU terbukti sangat stabil sehingga hanya membutuhkan dropout rate kecil (**0.168**). Sebaliknya, SimpleRNN dan LSTM membutuhkan dropout yang sangat ketat (~**0.41**) untuk mereduksi risiko overfitting karena kompleksitas model.

4. **Batch Size:**
   Batch size **32** dipilih oleh LSTM dan GRU. Batch size yang lebih kecil memberikan pembaruan bobot yang lebih sering dan dinamis per epoch, yang sering kali membantu model keluar dari lokal minimum selama proses optimasi.

### 7.3. Visualisasi Hasil Eksperimen

#### 1. Riwayat Optimasi Optuna (Optimization History)
Grafik di bawah ini memvisualisasikan nilai akurasi validasi di setiap trial beserta nilai terbaik yang ditemukan sejauh ini (*running best*).

* **SimpleRNN Optimization History:**
  ![RNN Optuna History](optuna_history_RNN.png)
  
* **LSTM Optimization History:**
  ![LSTM Optuna History](optuna_history_LSTM.png)
  
* **GRU Optimization History:**
  ![GRU Optuna History](optuna_history_GRU.png)

#### 2. Kurva Pelatihan Model Terbaik (Loss & Accuracy)
Kurva di bawah ini menunjukkan perbandingan loss dan akurasi pada data training dan validation selama proses pelatihan ulang model terbaik.

* **SimpleRNN Training History (Latih ulang 8 epochs):**
  ![RNN Training History](training_history_RNN.png)
  
* **LSTM Training History (Latih ulang 6 epochs):**
  ![LSTM Training History](training_history_LSTM.png)
  
* **GRU Training History (Latih ulang 7 epochs):**
  ![GRU Training History](training_history_GRU.png)

#### 3. Confusion Matrix Evaluasi Akhir (Data Test)
Matriks di bawah ini menunjukkan detail klasifikasi benar dan salah untuk ulasan negatif (0) dan positif (1) pada data test.

* **SimpleRNN Confusion Matrix:**
  ![RNN Confusion Matrix](confusion_matrix_RNN.png)
  
* **LSTM Confusion Matrix:**
  ![LSTM Confusion Matrix](confusion_matrix_LSTM.png)
  
* **GRU Confusion Matrix:**
  ![GRU Confusion Matrix](confusion_matrix_GRU.png)

### 7.4. Kendala Selama Eksperimen
1. **Waktu Komputasi CPU:** Model sekuensial dilatih secara berurutan token demi token, sehingga proses pelatihan pada CPU memerlukan waktu yang cukup lama. Untuk mengatasi kendala ini, digunakan subset 10,000 data dengan panjang urutan maksimal 150 token, yang terbukti cukup untuk melatih model secara representatif.
2. **Varian Akurasi RNN:** SimpleRNN sangat sensitif terhadap inisialisasi bobot dan parameter learning rate. Banyak trial RNN menghasilkan akurasi validation sekitar $0.50$ akibat hilangnya informasi gradien (*vanishing gradient*).

---

## 8. Kesimpulan
1. **Optuna** telah membuktikan efisiensinya dalam menemukan kombinasi hyperparameter optimal secara otomatis melalui algoritma TPE, menghemat waktu eksplorasi manual secara signifikan.
2. Arsitektur **GRU** merupakan model terbaik dalam klasifikasi sentimen ulasan film IMDB ini dengan akurasi test sebesar **82.70%** dan F1-score sebesar **84.00%**.
3. **LSTM** berada di posisi kedua dengan akurasi **80.80%**, sementara **SimpleRNN** memiliki akurasi terendah (**79.30%**).
4. Untuk tugas pemrosesan teks sekuensial, kombinasi **learning rate kecil** ($0.00015$ - $0.00020$), **batch size kecil** (32), dan regulasi **dropout** yang memadai sangat krusial dalam menghasilkan model yang konvergen dan memiliki kemampuan generalisasi yang baik.

---

## 9. Referensi
1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural computation*, 9(8), 1735-1780.
2. Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *arXiv preprint arXiv:1406.1078*.
3. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery & data mining* (pp. 2623-2631).
4. Chollet, F. (2018). *Deep learning with Python*. Manning Publications Co.
