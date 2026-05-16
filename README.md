# MBG Tweet Classification

Proyek ini adalah solusi untuk kompetisi klasifikasi teks multikelas pada tweet berbahasa Indonesia terkait program **Makan Bergizi Gratis (MBG)**. Pipeline yang dikembangkan mengoptimalkan metrik **Balanced Accuracy** dengan mengatasi masalah ketidakseimbangan kelas (class imbalance) serta memaksimalkan performa pada environment yang terbatas (VRAM 6GB).

## 🚀 Fitur Utama

- **Pretrained Language Models:** Menggunakan model berbasis Transformer spesifik bahasa Indonesia (`indobenchmark/indobert-base-p1`) dan multilingual (`xlm-roberta-base`).
- **Stratified K-Fold Cross Validation:** Memastikan distribusi kelas yang konsisten di seluruh fold (5 Fold).
- **Minority Class Augmentation:** Melakukan *word dropout* pada kelas minoritas untuk menyeimbangkan data training tanpa menggunakan data eksternal.
- **Advanced Loss Function:** Menggunakan **Focal Loss** yang dikombinasikan dengan *Class Weights* dan *Label Smoothing* untuk memfokuskan pembelajaran pada kelas yang sulit ditebak.
- **Robustness:** 
  - **Multi-sample Dropout** pada layer classifier.
  - **Fast Gradient Method (FGM)** Adversarial Training (opsional) untuk ketahanan terhadap noise.
- **Pseudo-labeling:** Melakukan *self-training* pada dataset uji (test set) dengan tingkat kepercayaan tinggi (confidence threshold > 0.95) untuk memperkaya data latih.
- **Threshold Optimization:** Melakukan pergeseran *decision boundary* untuk setiap kelas guna memaksimalkan skor Balanced Accuracy pada dataset Out-Of-Fold (OOF).
- **Multi-Model Ensembling:** Menggabungkan prediksi dari berbagai model melalui pencarian *weight* yang optimal untuk meningkatkan performa akhir.

## 📂 Struktur Repositori

Terdapat dua script utama dalam proyek ini:

1. **`train.py`**  
   Script untuk melatih satu model utama (secara default `indobenchmark/indobert-base-p1`). Script ini mencakup seluruh pipeline dari prapemrosesan teks, pelatihan K-Fold, optimisasi threshold per kelas, hingga pseudo-labeling. Menghasilkan file submission `submission.xlsx` di dalam folder `outputs`.

2. **`ensemble.py`**  
   Script untuk melatih beberapa model secara berurutan (misal: IndoBERT dan XLM-RoBERTa), dan melakukan penggabungan (ensemble) prediksi. Pencarian bobot (weight) ensemble yang optimal dilakukan pada hasil OOF masing-masing model untuk mendapatkan prediksi akhir yang paling maksimal. Menghasilkan `submission_ensemble.xlsx`.

## ⚙️ Persyaratan Sistem

- Python 3.8+
- PyTorch (dengan dukungan CUDA, dioptimalkan untuk VRAM 6GB seperti RTX 3060/4050 Laptop)
- Transformers & HuggingFace Hub
- scikit-learn
- pandas, numpy, openpyxl, tqdm

Untuk menginstal pustaka yang dibutuhkan:
```bash
pip install torch transformers scikit-learn pandas numpy openpyxl tqdm python-dotenv
```

## 📁 Struktur Folder Dataset

Pastikan file dataset diletakkan di dalam folder `dataset/` pada direktori kerja Anda dengan nama berikut:
- `dataset/case_1_labeled_data.xlsx` (Data latih dengan label)
- `dataset/case_1_text_to_predict.xlsx` (Data uji yang akan diprediksi)
- `dataset/case_1_template_sheet.xlsx` (Template untuk penyerahan hasil/submission)

## 🏃‍♂️ Cara Penggunaan

### 1. Melatih Single Model
Untuk menjalankan pipeline pelatihan model tunggal:
```bash
python train.py
```
Output, model terbaik per fold, metrik hasil, dan file `submission.xlsx` akan tersimpan di dalam folder `outputs/` dan `models/`.

### 2. Melatih Multi-Model Ensemble
Untuk melatih beberapa model dan menggabungkan prediksinya (memerlukan waktu komputasi lebih lama):
```bash
python ensemble.py
```
Model akan dilatih satu per satu. Setelah selesai, skrip akan mencari kombinasi bobot (weights) terbaik dan optimisasi threshold secara otomatis. Hasil akan disimpan sebagai `outputs/submission_ensemble.xlsx`.

## 📊 Detail Hyperparameter

Hyperparameter disesuaikan untuk berjalan di GPU lokal dengan VRAM 6GB:
- **Max Length:** 128 tokens
- **Batch Size:** 8 (dengan Gradient Accumulation Steps = 4, menghasilkan effective batch size = 32)
- **Learning Rate:** 2e-5 dengan layer-wise learning rate decay
- **Epochs:** 10
- **Focal Loss Gamma:** 2.0
- **Label Smoothing:** 0.05
- **Optimizer:** AdamW dengan cosine schedule with warmup

## ⚖️ Penanganan Data Tidak Seimbang
- Kelas minoritas yang berjumlah di bawah ambang batas (contoh: < 500) akan ditambahkan sampelnya (augmentasi) secara dinamis per fold pada data train menggunakan teknik penghapusan sebagian kata (word dropout).
- Pembobotan metrik `compute_class_weight('balanced')` dari scikit-learn digunakan secara langsung pada perhitungan *loss*.
- Tahap akhir melakukan pencarian *threshold boundary* untuk tiap kelas menggunakan grid search untuk memaksimalkan Balanced Accuracy, sangat krusial untuk mendongkrak skor kelas seperti "Ekonomi" atau "Sasaran Penerima".
