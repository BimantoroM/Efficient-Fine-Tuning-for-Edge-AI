# Efficient Fine Tuning untuk Edge AI: DistilBERT + LoRA pada IMDB

Proyek ini melakukan fine tuning **DistilBERT** dengan **LoRA** (PEFT) untuk klasifikasi sentimen **IMDB**, lalu mengexport model ke **ONNX**, menerapkan **dynamic quantization INT8**, dan membandingkan PyTorch, ONNX, dan ONNX INT8 dari sisi akurasi, ukuran, dan kecepatan inference untuk deployment di perangkat edge.

## Ringkasan hasil

| Model | Ukuran | Waktu per sampel | Accuracy | F1 macro |
|---|---|---|---|---|
| PyTorch (merged) | 267.8 MB | 144.9 ms | 0.850 | 0.8499 |
| ONNX FP32 | 268.0 MB | 122.8 ms (1.18x lebih cepat) | 0.850 | 0.8499 |
| ONNX INT8 | 67.4 MB (3.97x lebih kecil) | 83.3 ms (1.74x lebih cepat) | 0.840 | 0.8398 |

Waktu diukur di CPU Colab dengan 1 thread, batch 1, pada 1,000 data test.

## Temuan utama

* **LoRA efisien:** hanya 739,586 dari 67.7 juta parameter (1.09%) yang dilatih pada baseline. Adapter hanya 3.6 MB.
* **Parameter lebih banyak tidak menaikkan akurasi:** rank 16 dan semua layer attention menghasilkan F1 validation yang sama dengan baseline (sekitar 0.847). Learning rate 5e-5 menurunkan F1 sebesar 1.9 poin.
* **Selisih test tidak signifikan:** konfigurasi terbaik 0.850 vs baseline 0.842 (uji binomial p = 0.215).
* **Penyebab kesalahan utama adalah pemotongan teks:** 89.3% ulasan terpotong di 128 token. Accuracy pada teks utuh 0.911, pada teks terpotong 0.832.
* **Export ONNX konsisten:** ONNX FP32 menghasilkan prediksi yang 100% sama dengan PyTorch. INT8 menurunkan accuracy sekitar 1 poin, tetapi model sekitar 4x lebih kecil.

## Pengaturan eksperimen

| Komponen | Nilai |
|---|---|
| Dataset | `stanfordnlp/imdb` (Hugging Face), 2 kelas |
| Pembagian data | 5,000 train, 1,000 validation, 1,000 test, seed 42 |
| Preprocessing | `max_length=128`, padding dinamis, tanpa data leakage |
| Model | `distilbert-base-uncased` |
| LoRA baseline | `r=8`, `lora_alpha=16`, target `q_lin` dan `v_lin`, 3 epoch |
| Export | ONNX opset 14, `max_length` 128 |
| Quantization | `onnxruntime.quantization.quantize_dynamic` (INT8) |

Empat konfigurasi yang dibandingkan: baseline, rank 16, learning rate 5e-5, dan LoRA pada semua layer attention. Pemilihan konfigurasi terbaik memakai data validation, bukan data test.

## Isi notebook

1. Persiapan environment dan konfigurasi
2. Konsep LoRA dan parameter yang dilatih
3. Pengambilan data dan eksplorasi
4. Preprocessing dan pembagian data
5. Pemodelan DistilBERT + LoRA
6. Evaluasi (accuracy, F1 macro, confusion matrix, kurva loss, analisis kesalahan)
7. Hyperparameter tuning
8. Merge adapter, export ONNX, dan quantization INT8
9. Inference dan perbandingan PyTorch vs ONNX vs ONNX INT8
10. Insight dan rekomendasi deployment

## Cara menjalankan

1. Buka notebook `DSML43_DayEC4_IMDB_LoRA_ONNX_Assignment_v7.ipynb` di Google Colab.
2. Aktifkan GPU: **Runtime, Change runtime type, T4 GPU**.
3. Jalankan semua sel dari atas ke bawah (**Run all**). Sel instalasi memasang dependensi yang dibutuhkan:

```bash
pip install -q transformers peft datasets accelerate onnx onnxruntime onnxscript scikit-learn matplotlib pandas
pip install -q --upgrade torchao
```

Perkiraan waktu: training sekitar 1 menit per konfigurasi di GPU T4, dan benchmark inference beberapa menit di CPU.

## Struktur repositori

```text
.
├── DSML43_DayEC4_IMDB_LoRA_ONNX_Assignment_v7.ipynb   # notebook utama
├── README.md
```

## Rekomendasi deployment

* **ONNX INT8** untuk perangkat edge dengan memori terbatas (sekitar 4x lebih kecil, turun sekitar 1 poin accuracy).
* **ONNX FP32** bila akurasi tidak boleh berubah (hasil identik dengan PyTorch dan 1.18x lebih cepat).
* Ukur ulang waktu inference di perangkat target, karena hasil di sini diukur di CPU Colab.

## Keterbatasan

* Teks dipotong di 128 token sesuai ketentuan tugas, sehingga kalimat kesimpulan di akhir ulasan panjang bisa terlewat.
* Data training hanya 5,000 sampel.
* Selisih antar konfigurasi LoRA yang baik berada dalam ketidakpastian statistik pada 1,000 data test.

## Tools

Python, PyTorch, Hugging Face Transformers, PEFT, Datasets, ONNX, ONNX Runtime, scikit-learn, Matplotlib, Google Colab.

