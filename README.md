# ASAG-RAG

Penilaian jawaban singkat otomatis (Automatic Short Answer Grading) berbasis Retrieval-Augmented Generation pada dataset SciEntsBank.

Dina Al Fatihah Nur Fauziah, 251012000067
Magister Teknik Informatika, Universitas Pamulang
Ujian Akhir Semester, Advanced Natural Language Processing

Website: https://dinaalnf.github.io/ASAG-RAG/

## Konfigurasi

| Kode | Konfigurasi |
|---|---|
| E1 | Zero-shot: jawaban siswa saja |
| E2 | Zero-shot: jawaban + pertanyaan + jawaban rujukan |
| E3 | 5 contoh acak dari pertanyaan yang sama |
| E4 | 5 contoh dari retrieval dengan encoder pralatih |
| E5 | 5 contoh dari retrieval dengan encoder di-fine-tune |
| E6 | UQ dan UD: 5 contoh dari pertanyaan paling mirip pada data latih |

LLM penilai: Qwen2.5-3B-Instruct. Encoder: all-MiniLM-L6-v2. Indeks vektor: FAISS.

## Hasil (macro-F1 3-way, %)

| Kode | UA | UQ | UD |
|---|---|---|---|
| E1 | 27,29 | 26,47 | 25,55 |
| E2 | 38,25 | 41,24 | 40,84 |
| E3 | 45,31 | - | - |
| E4 | 45,38 | - | - |
| E5 | 47,58 | - | - |
| E6 | - | 40,36 | 45,71 |
| KNN tanpa LLM (contoh E5 / E6) | 61,57 | 35,48 | 32,29 |

- Informasi rujukan paling membantu LLM. Pertanyaan dan jawaban rujukan menaikkan macro-F1 pada UA dari 27,29 (E1) menjadi 38,25 (E2).
- Contoh berlabel menaikkan macro-F1 pada UA menjadi 45,31 (contoh acak, E3) dan 45,38 (retrieval, E4).
- Retrieval belum terbukti lebih baik daripada contoh acak. Selisih E4 dan E3 serta selisih E5 dan E4 masih melewati nol.
- Contoh dari pertanyaan lain (E6) membantu pada UD, dari 40,84 menjadi 45,71. Pada UQ macro-F1 tidak naik (41,24 menjadi 40,36).
- Pada UA, KNN tanpa LLM lebih baik daripada LLM dengan contoh yang sama: 61,57 berbanding 47,58 pada E5. Retrieval-nya berguna, tetapi LLM 3B belum memanfaatkannya dengan baik.
- Kelas contradictory paling sulit. Pada E3 sampai E5, LLM hanya memilihnya untuk sekitar 1 sampai 2% jawaban.

Semua metrik ada di `results/metrics_summary.csv`.

## Keterbatasan

- Hanya satu LLM kecil yang diuji, jadi angkanya tidak setara dengan hasil Claude pada Wang dan Ormerod (2024).
- Prompt memakai kerangka Lampiran B tanpa disetel ulang. Instruksinya berbahasa Indonesia, sedangkan datanya berbahasa Inggris.
- Encoder E5 di-fine-tune sekali untuk semua pertanyaan, bukan per pertanyaan.
- SciEntsBank sudah lama dipublikasikan, jadi LLM mungkin pernah melihatnya saat pralatih.

## Struktur

```
ASAG-RAG/
├── ASAG_RAG_SciEntsBank.ipynb   notebook utama
├── app.py                       demo penilaian (Gradio)
├── requirements.txt             daftar library
├── index.html, css/, js/        website proyek
├── src/
│   ├── data.py                  muat dan praproses SciEntsBank
│   ├── retriever.py             embedding dan indeks vektor
│   ├── grader.py                prompt dan pemanggilan LLM
│   └── evaluate.py              accuracy, macro-F1, weighted-F1
└── results/
    ├── predictions_*.csv        prediksi per konfigurasi
    ├── metrics_summary.csv      ringkasan metrik
    ├── differences.csv          selisih antar konfigurasi
    └── f1_per_class.csv         F1 setiap kelas
```

## Menjalankan

Buka notebook di Google Colab dengan T4 GPU, lalu pilih Run all. Prediksi yang sudah ada di `results/` dipakai langsung. Hapus berkas `predictions_*.csv` untuk menghitung ulang.

Di komputer sendiri (GPU NVIDIA dengan VRAM 8 GB):

```
pip install -r requirements.txt
python app.py
```

## Sumber

- Dataset: [nkazi/SciEntsBank](https://huggingface.co/datasets/nkazi/SciEntsBank), CC BY 4.0. Dzikovska et al. (2013), SemEval-2013 Task 7.
- Wang dan Ormerod (2024), [arXiv:2408.03811](https://arxiv.org/abs/2408.03811).
