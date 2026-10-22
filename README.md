# Integrasi Small Language Model dengan Model Audio untuk Asisten Penilaian Bacaan Tahsin Qiroah

Implementasi skripsi yang mengintegrasikan **Convolutional Neural Network (CNN)** untuk menilai ketepatan bacaan **ghunnah** dengan **Small Language Model (SLM) Qwen2.5-1.5B-Instruct** untuk menghasilkan umpan balik dalam bahasa Indonesia.

> **Konteks penelitian:** Repositori ini merupakan bagian dari skripsi **Azhar Zuhro (NIM 442023611003)** pada Program Studi Teknik Informatika, Fakultas Sains dan Teknologi, Universitas Darussalam Gontor (2026/1448). Komponen asisten penilaian ini merupakan bagian dari proyek kelompok aplikasi **Web Talaqqi**. Fokus penelitian dibatasi pada alur inferensi asisten penilaian, yaitu menerima audio, mengklasifikasikan bacaan ghunnah, dan menyampaikan umpan balik.

---

## Daftar Isi

- [Ringkasan Penelitian](#ringkasan-penelitian)
- [Fitur Utama](#fitur-utama)
- [Arsitektur Sistem](#arsitektur-sistem)
- [Struktur Repositori](#struktur-repositori)
- [Dataset](#dataset)
- [Prapemrosesan Audio](#prapemrosesan-audio)
- [Model CNN](#model-cnn)
- [Integrasi dengan Small Language Model](#integrasi-dengan-small-language-model)
- [Instalasi](#instalasi)
- [Konfigurasi](#konfigurasi)
- [Menjalankan Aplikasi](#menjalankan-aplikasi)
- [Cara Penggunaan](#cara-penggunaan)
- [Hasil Evaluasi](#hasil-evaluasi)
- [Pembahasan](#pembahasan)
- [Kesimpulan dan Saran](#kesimpulan-dan-saran)
- [Menjalankan Notebook](#menjalankan-notebook)
- [Keterbatasan](#keterbatasan)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)
- [Pemecahan Masalah](#pemecahan-masalah)
- [Sitasi](#sitasi)
- [Lisensi](#lisensi)

---

## Ringkasan Penelitian

Penilaian bacaan tahsin qiroah umumnya masih membutuhkan pendampingan langsung dari guru. Akibatnya, pelajar tidak selalu memperoleh penilaian ketika berlatih secara mandiri. Di sisi lain, penelitian penilaian tajwid otomatis yang sudah ada umumnya baru menghasilkan label klasifikasi, belum disertai umpan balik.

Penelitian ini mengintegrasikan model audio dengan SLM untuk mengisi celah tersebut:

- **Pernyataan masalah:** sistem penilaian otomatis bacaan ghunnah umumnya hanya memberikan hasil klasifikasi benar atau salah tanpa disertai umpan balik.
- **Tujuan:** mengintegrasikan model audio CNN dengan SLM untuk menghasilkan klasifikasi dan umpan balik bacaan ghunnah.
- **Fokus:** hukum ghunnah pada Surah Maryam ayat **4, 5, 7, dan 8**.
- **Keluaran:** status `BENAR`/`SALAH` dari CNN dan satu kalimat umpan balik bahasa Indonesia dari SLM.

Sistem berfungsi sebagai **asisten penilaian awal** dan tidak menggantikan peran ustadz atau guru tahsin. Sistem juga tidak memberikan diagnosis rinci berupa huruf, ayat, atau durasi kesalahan.

---

## Fitur Utama

- **Klasifikasi ghunnah** menjadi `BENAR` (label `0`) atau `SALAH` (label `1`) menggunakan CNN.
- **Praproses audio otomatis**: mono 16 kHz, silence trimming, Log-Mel Spectrogram, z-score normalization, serta cropping/padding ke 8 detik (501 frame).
- **Validasi audio hening** sebelum inference agar rekaman yang terlalu pelan tidak dianalisis.
- **Umpan balik bahasa alami** dari Qwen2.5-1.5B-Instruct berdasarkan `error_explanation` pada metadata.
- **Pemisahan tanggung jawab**: CNN menentukan label; SLM hanya menyusun ulang umpan balik dan tidak mengubah keputusan klasifikasi.
- **Fallback tanpa token**: jika `HF_TOKEN` tidak tersedia, aplikasi tetap berjalan dengan kalimat umpan balik dasar.
- **Antarmuka Streamlit** untuk mengunggah audio, memutar pratinjau, dan menjalankan analisis.
- **Evaluasi lengkap** di notebook: speaker-independent split, evaluasi test set, uji stabilitas 5 seed, dan BERTScore F1.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A[Audio latihan pengguna] --> B[Decode audio<br/>mono 16 kHz]
    B --> C{Validasi audio<br/>hening?}
    C -- Ya --> D[Peringatan:<br/>suara terlalu pelan]
    C -- Tidak --> E[Silence trimming]
    E --> F[Log-Mel Spectrogram<br/>64 x 501 x 1]
    F --> G[CNN GhunnahCNN]
    G --> H{Probabilitas SALAH<br/>>= 0,50?}
    H -- Tidak --> I[Label 0 = BENAR]
    H -- Ya --> J[Label 1 = SALAH]
    I --> K[Ambil error_explanation<br/>sesuai label]
    J --> K
    K --> L[Qwen2.5-1.5B-Instruct]
    L --> M[Umpan balik satu kalimat]
```

Keputusan `BENAR`/`SALAH` sepenuhnya berasal dari CNN. SLM tidak menerima audio dan tidak melakukan analisis terhadap bacaan.

---

## Struktur Repositori

```
.
├── app.py                          # Aplikasi Streamlit: inference + umpan balik
├── LICENSE                         # Lisensi MIT
├── requirements.txt                # Dependensi Python
├── packages.txt                    # Dependensi sistem (ffmpeg)
├── secrets.example.toml            # Contoh konfigurasi token Hugging Face
├── data/
│   └── metadata.csv                # Metadata audio + error_explanation
├── model/
│   └── best_cnn.keras              # Bobot CNN terbaik (val_loss terendah)
└── notebook/
    └── skripsi-ghunnah-cnn-slm.ipynb   # Training CNN + integrasi & evaluasi SLM
```

| Berkas | Keterangan |
| --- | --- |
| `app.py` | Implementasi alur inferensi asisten penilaian pada antarmuka Streamlit. |
| `LICENSE` | Lisensi MIT untuk proyek ini. |
| `model/best_cnn.keras` | Model CNN terbaik hasil training (25.857 parameter). |
| `data/metadata.csv` | Metadata rekaman: `filename`, `label`, `label_name`, `error_type`, `error_explanation`. |
| `notebook/skripsi-ghunnah-cnn-slm.ipynb` | Seluruh eksperimen: load data, split, training, evaluasi CNN, integrasi SLM, dan BERTScore. |
| `requirements.txt` | Dependensi Python untuk aplikasi. |
| `packages.txt` | Berisi `ffmpeg` untuk deployment Streamlit Cloud. |
| `secrets.example.toml` | Contoh isi `.streamlit/secrets.toml`. |

---

## Dataset

Dataset merupakan rekaman bacaan ghunnah pada **Surah Maryam ayat 4, 5, 7, dan 8**, dikumpulkan dari santri dan anak-anak di lingkungan sekolah.

- **Total terkumpul:** 800 rekaman.
- **Tidak digunakan:** 10 rekaman karena suara kurang jelas atau terdapat gangguan.
- **Dataset akhir:** **790 rekaman dari 200 pembicara**.
- **Distribusi label:** **401 BENAR** (label `0`) dan **389 SALAH** (label `1`).
- **Format:** `.wav`, dilengkapi `metadata.csv`.
- **Pelabelan:** dilakukan oleh empat pelabel yang bersanad di bidang pembacaan Al-Qur'an — Asrarul Aqsha, Muhamad Abdan Khoiri, Muhammad Fadhluddin, dan Faizal Zein Permadi.

Setiap pembicara ditargetkan memiliki empat rekaman sesuai empat ayat yang digunakan. Penjelasan kesalahan (`error_explanation`) disertakan untuk rekaman berlabel `SALAH`, sedangkan rekaman `BENAR` berisi kalimat apresiasi.

### Catatan tentang `metadata.csv`

Berkas `data/metadata.csv` yang disertakan berisi **794 baris**:

| Cakupan | Baris | BENAR | SALAH |
| --- | ---: | ---: | ---: |
| ID1–ID200 (sesuai skripsi) | 790 | 401 | 389 |
| ID201–ID202 (tambahan) | 4 | 2 | 2 |
| **Total berkas** | **794** | **403** | **391** |

Empat baris tambahan berasal dari dua pembicara di luar 200 pembicara yang dilaporkan pada skripsi. Untuk mereproduksi angka pada BAB IV, gunakan subset **ID1–ID200**.

### Speaker-Independent Split

Data dibagi **berdasarkan pembicara** sehingga tidak ada pembicara yang muncul di lebih dari satu subset:

| Subset | Audio | Pembicara |
| --- | ---: | ---: |
| Training | 632 | 160 |
| Validation | 80 | 20 |
| Testing | 78 | 20 |

Pendekatan ini digunakan agar model diuji pada suara pembicara yang tidak pernah dilihat saat pelatihan.

---

## Prapemrosesan Audio

| Parameter | Nilai |
| --- | --- |
| Sampling rate | 16.000 Hz, mono |
| Silence trimming | `librosa.effects.trim(top_db=30)` |
| Jumlah Mel bins | 64 |
| `n_fft` | 1.024 |
| `hop_length` | 256 |
| Durasi acuan | 8 detik |
| Target frame | 501 |
| Dimensi input CNN | `64 × 501 × 1` |
| Normalisasi | z-score per sampel |
| Penyeragaman panjang | Cropping jika > 501 frame; padding di akhir jika < 501 frame |

**Augmentasi (hanya data latih):**

- Random gain (perubahan volume acak).
- Penambahan noise.
- Time shifting.

Data validation dan testing tidak diberi augmentasi.

---

## Model CNN

Arsitektur `GhunnahCNN` menggunakan tiga blok konvolusi:

```
Input (64, 501, 1)
├── Conv2D(16, 3x3, same) → BatchNorm → ReLU → MaxPooling2D(2,1)
├── Conv2D(32, 3x3, same) → BatchNorm → ReLU → MaxPooling2D(2,1)
├── Conv2D(64, 3x3, same) → BatchNorm → ReLU → MaxPooling2D(2,1)
├── SpatialDropout2D(0.15)
├── GlobalAveragePooling2D
├── Dropout(0.30)
├── Dense(32, ReLU)
├── Dropout(0.15)
└── Dense(1, Sigmoid)  → probabilitas SALAH
```

| Konfigurasi Training | Nilai |
| --- | --- |
| Optimizer | AdamW |
| Learning rate awal | 0,001 |
| Weight decay | 1 × 10⁻⁴ |
| Gradient clipping | 5,0 |
| Batch size | 16 |
| Maksimum epoch | 50 |
| Loss | Binary Cross-Entropy |
| EarlyStopping | `val_loss`, patience 10 |
| ReduceLROnPlateau | factor 0,5, patience 5, min LR 1 × 10⁻⁶ |
| Dropout | 0,30 |
| Threshold klasifikasi | 0,50 |
| Seed utama | 42 |

Karena output berupa satu nilai sigmoid, `P(BENAR) = 1 − P(SALAH)`. Rekaman diklasifikasikan `SALAH` jika `P(SALAH) ≥ 0,50`, selain itu `BENAR`.

**Hasil pelatihan eksperimen utama:**

| Keterangan | Nilai |
| --- | --- |
| Epoch terbaik | 45 dari 50 |
| Validation loss | 0,5586 |
| Validation accuracy | 76,25% |
| Validation precision | 72,34% |
| Validation recall | 85,00% |

Model terbaik disimpan sebagai `best_cnn.keras` berdasarkan `val_loss` terendah.

---

## Integrasi dengan Small Language Model

Alur integrasi:

1. CNN menghasilkan status `BENAR` atau `SALAH` beserta probabilitas prediksi.
2. Sistem memilih `error_explanation` yang sesuai dengan label dari `metadata.csv`.
3. `error_explanation` disusun menjadi prompt untuk Qwen2.5-1.5B-Instruct.
4. SLM menghasilkan **tepat satu kalimat** umpan balik dalam bahasa Indonesia.
5. Jika SLM gagal atau `HF_TOKEN` tidak tersedia, kalimat dasar digunakan apa adanya.

**Aturan prompt SLM:**

- Bahasa Indonesia formal dan natural.
- Tidak menambah informasi baru.
- Tidak mengubah inti makna kalimat dasar.
- Maksimal satu kalimat.
- Santun, memotivasi, dan seperti guru mengaji.
- Untuk label `BENAR`: apresiasi tanpa pujian berlebihan.
- Untuk label `SALAH`: fokus pada perbaikan bacaan ghunnah.

| Konfigurasi SLM | Nilai |
| --- | --- |
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Framework (notebook) | PyTorch / `transformers` |
| Max new tokens | 80 |
| Temperature | 0,4 |
| Repetition penalty | 1,1 |
| Seed generasi | 2026 |
| Metrik evaluasi | BERTScore F1 (`xlm-roberta-base`) |

> Di **notebook**, Qwen dijalankan secara lokal. Di **aplikasi Streamlit**, Qwen dipanggil melalui `huggingface_hub.InferenceClient`, sehingga bobot model tidak perlu diunduh.

---

## Instalasi

### Prasyarat

- Python **3.11+** (disarankan 3.11 atau 3.12)
- **ffmpeg** terpasang di sistem
- RAM minimal ±4 GB (aplikasi tidak memuat Qwen secara lokal)

### Langkah

```bash
# 1. Masuk ke direktori proyek
cd skripsi-ghunnah-slm-main

# 2. Buat dan aktifkan virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate.bat     # Windows (cmd)
# .venv\Scripts\Activate.ps1     # Windows (PowerShell)

# 3. Pasang dependensi Python
pip install --upgrade pip
pip install -r requirements.txt

# 4. Pasang ffmpeg (contoh Debian/Ubuntu)
sudo apt-get update && sudo apt-get install -y ffmpeg
```

Pada **Streamlit Community Cloud**, `packages.txt` sudah berisi `ffmpeg` sehingga dependensi sistem dipasang otomatis.

---

## Konfigurasi

Aplikasi membaca kredensial dari `st.secrets`, lalu dari variabel lingkungan.

```bash
mkdir -p .streamlit
cp secrets.example.toml .streamlit/secrets.toml
```

Isi `.streamlit/secrets.toml`:

```toml
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
HF_PROVIDER = "auto"
```

Alternatif tanpa berkas secrets:

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
export HF_PROVIDER="auto"
```

| Variabel | Wajib | Default | Keterangan |
| --- | --- | --- | --- |
| `HF_TOKEN` | Tidak | kosong | Token Hugging Face untuk Inference API. Tanpa token, aplikasi memakai umpan balik dasar. |
| `HF_PROVIDER` | Tidak | `auto` | Provider inference Hugging Face. |

> Jangan meng-commit `.streamlit/secrets.toml` ke repositori publik karena berisi token rahasia.

---

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Buka alamat yang ditampilkan (biasanya `http://localhost:8501`). Aplikasi akan memuat `model/best_cnn.keras` dan `data/metadata.csv`, lalu menampilkan formulir unggah audio.

Jika model tidak ditemukan atau bentuk inputnya tidak sesuai, aplikasi berhenti dan menampilkan pesan galat.

---

## Cara Penggunaan

1. Siapkan rekaman bacaan Surah Maryam ayat **4, 5, 7, atau 8** (format `wav`, `mp3`, `m4a`, `mp4`, `ogg`, atau `flac`).
2. Unggah berkas audio pada aplikasi.
3. Putar pratinjau untuk memastikan audio terdengar.
4. Klik **Analisis File Audio**.
5. Aplikasi menampilkan **Umpan Balik** berupa satu kalimat.

| Kondisi | Tampilan |
| --- | --- |
| Audio valid, label `0` | Umpan balik apresiasi (BENAR). |
| Audio valid, label `1` | Umpan balik perbaikan (SALAH). |
| Audio terlalu hening/pelan | Peringatan: *"Suara tidak terdengar atau terlalu pelan."* |
| Audio gagal didekode | Pesan galat berisi detail kesalahan. |

Probabilitas internal tidak ditampilkan kepada pengguna; aplikasi hanya menampilkan umpan balik.

---

## Hasil Evaluasi

### Pengujian Model CNN pada Data Uji

Model diuji menggunakan 78 data uji dengan threshold 0,50.

| Metrik | Hasil |
| --- | ---: |
| Akurasi | **70,51%** |
| Macro F1 | **70,47%** |
| Prediksi benar | 55 dari 78 |
| Salah klasifikasi | 23 dari 78 |

**Classification report:**

| Kelas | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| BENAR | 0,74 | 0,65 | 0,69 |
| SALAH | 0,67 | 0,76 | 0,72 |

**Confusion matrix:**

| Data aktual | Diprediksi BENAR | Diprediksi SALAH |
| --- | ---: | ---: |
| BENAR (40) | 26 | 14 |
| SALAH (38) | 9 | 29 |

Kelas `SALAH` memiliki recall lebih tinggi (0,76) dibanding kelas `BENAR` (0,65), sehingga model lebih banyak berhasil mengenali rekaman yang sebenarnya salah. Namun, masih terdapat 9 rekaman `SALAH` yang diprediksi `BENAR`. Dalam konteks asisten penilaian, kondisi ini berisiko karena pengguna dapat menganggap bacaannya sudah tepat.

### Pengujian Multi-Seed

| Random seed | Akurasi | Macro F1 |
| --- | ---: | ---: |
| 42 | 70,51% | 70,47% |
| 123 | 71,79% | 71,78% |
| 21 | 74,36% | 74,36% |
| 7 | 73,08% | 72,97% |
| 99 | 69,23% | 68,21% |
| **Rata-rata** | **71,79%** | **71,56%** |
| **Standar deviasi** | **2,03%** | **2,36%** |

Variasi antar seed menunjukkan pengaruh pengacakan selama pelatihan, tetapi rata-rata performa masih berada pada kisaran yang berdekatan.

### Evaluasi Small Language Model

Evaluasi dilakukan pada 20 sampel data uji (10 `BENAR` dan 10 `SALAH`). Umpan balik SLM dibandingkan dengan `error_explanation` sebagai teks referensi menggunakan BERTScore F1 dengan model `xlm-roberta-base`.

| Metrik | Hasil |
| --- | ---: |
| Jumlah sampel | 20 |
| BERTScore F1 keseluruhan | **0,9054** |
| BERTScore F1 — BENAR | 0,9027 |
| BERTScore F1 — SALAH | 0,9081 |

Nilai tersebut menunjukkan kesesuaian semantik yang tinggi antara umpan balik SLM dan teks referensi. BERTScore digunakan untuk menilai kesesuaian makna umpan balik, bukan ketepatan bacaan ghunnah.

---

## Pembahasan

- Model CNN mampu mengklasifikasikan bacaan ghunnah berdasarkan pola pada Log-Mel Spectrogram, dengan akurasi 70,51% dan Macro F1 70,47% pada pengujian utama.
- Speaker-independent split membuat pengujian dilakukan pada pembicara yang tidak ada di data latih. Hasil ini menunjukkan kemampuan generalisasi model terhadap pembicara baru, sekaligus menjelaskan mengapa performanya belum optimal.
- Jumlah dan variasi data latih masih terbatas, sehingga model belum sepenuhnya menangkap karakteristik suara pembicara yang beragam.
- Integrasi CNN dengan Qwen2.5-1.5B-Instruct berhasil menghasilkan umpan balik bahasa alami. CNN tetap menjadi penentu status bacaan, sedangkan SLM berperan pada tahap penyampaian hasil.
- Ketepatan umpan balik bergantung pada hasil klasifikasi CNN. Sistem ditujukan sebagai alat bantu penilaian awal, bukan pengganti penilaian langsung ustadz atau guru tahsin.

---

## Kesimpulan dan Saran

### Kesimpulan

1. Penelitian berhasil mengintegrasikan model audio CNN dengan Qwen2.5-1.5B-Instruct sebagai asisten penilaian bacaan tahsin qiroah pada hukum ghunnah.
2. Model CNN memperoleh akurasi **70,51%** dan Macro F1 **70,47%** pada data uji. Pengujian lima seed menghasilkan rata-rata akurasi **71,79% ± 2,03%** dan Macro F1 **71,56% ± 2,36%**.
3. Integrasi SLM menghasilkan umpan balik bahasa Indonesia dengan rata-rata BERTScore F1 **0,9054** pada 20 sampel.
4. Sistem dapat digunakan sebagai media bantu evaluasi awal, tetapi belum menggantikan peran guru karena hanya melakukan klasifikasi biner dan belum mendiagnosis kesalahan secara rinci.

### Saran Pengembangan

1. Menambah jumlah dan variasi dataset bacaan agar model mempelajari karakteristik suara yang lebih beragam.
2. Mengembangkan model agar dapat mengenali jenis atau bagian kesalahan ghunnah secara lebih spesifik.
3. Memperluas penelitian ke hukum tajwid lain, seperti mad, ikhfa, idgham, dan iqlab.
4. Menyempurnakan deployment pada Web Talaqqi melalui pengujian waktu respons, penggunaan sumber daya, keamanan layanan, dan jumlah pengguna.

---

## Menjalankan Notebook

Notebook `notebook/skripsi-ghunnah-cnn-slm.ipynb` dirancang untuk **Kaggle** dan memakai path absolut:

```python
DATA_DIR = "/kaggle/input/datasets/azharzuhro/data-gunnahv3"
AUDIO_DIR = os.path.join(DATA_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "metadata.csv")
OUTPUT_DIR = Path("/kaggle/working")
```

Sesuaikan path tersebut bila menjalankan secara lokal. Notebook akan:

1. Memasang dependensi (`librosa`, `tensorflow`, `scikit-learn`, `transformers`, `bert-score`, dan lain-lain).
2. Memuat metadata dan menampilkan distribusi label.
3. Melakukan speaker-independent split 80/10/10.
4. Membangun pipeline `tf.data` dan augmentasi.
5. Melatih CNN dengan `model.compile()` + `model.fit()` serta callbacks Keras.
6. Menyimpan `best_cnn.keras` dan `checkpoint_cnn_last_epoch.keras`.
7. Mengevaluasi test set, confusion matrix, dan stabilitas 5 seed.
8. Memuat Qwen2.5-1.5B-Instruct, menghasilkan umpan balik, lalu menghitung BERTScore F1.

Untuk menjalankan secara lokal, notebook membutuhkan GPU dengan VRAM memadai (±6–8 GB) untuk memuat Qwen2.5-1.5B.

---

## Keterbatasan

- Penelitian hanya menganalisis bacaan ghunnah pada **Surah Maryam ayat 4, 5, 7, dan 8**.
- Umpan balik hanya membahas ketepatan atau kesalahan penerapan ghunnah, tanpa rincian huruf, ayat, atau durasi.
- Model hanya melakukan klasifikasi biner `BENAR`/`SALAH` dan belum mengenali jenis kesalahan ghunnah.
- Jumlah dan variasi dataset masih terbatas; performa pada pembicara baru belum optimal.
- Audio diseragamkan ke **8 detik pertama** setelah silence trimming, sehingga bacaan yang lebih panjang dapat kehilangan sebagian informasi.
- Threshold klasifikasi tetap 0,50 dan tidak dikalibrasi per pengguna atau perangkat perekaman.
- Implementasi pada Web Talaqqi dibatasi pada alur inferensi. Pengujian keamanan, skalabilitas server, dan beban pengguna tidak menjadi fokus penelitian.

---

## Teknologi yang Digunakan

| Kategori | Teknologi |
| --- | --- |
| Antarmuka | Streamlit |
| Model audio | TensorFlow / Keras (CNN) |
| Pemrosesan audio | librosa, soundfile, pydub, ffmpeg |
| Small Language Model | Qwen2.5-1.5B-Instruct, PyTorch, transformers |
| Evaluasi | scikit-learn, BERTScore |
| Data | pandas, NumPy |

---

## Pemecahan Masalah

| Masalah | Penyebab umum | Solusi |
| --- | --- | --- |
| `Model CNN belum ditemukan.` | Berkas model tidak ada atau path berubah. | Pastikan model berada di `model/best_cnn.keras`. |
| `Input model harus (...)` | Bentuk input model berbeda. | Gunakan model hasil training dengan input `(64, 501, 1)`. |
| Audio gagal didekode | `ffmpeg` belum terpasang atau format tidak didukung. | Pasang `ffmpeg`, lalu coba format `wav`/`flac`. |
| Umpan balik tidak berubah | `HF_TOKEN` kosong atau Inference API gagal. | Isi `HF_TOKEN`; aplikasi otomatis memakai kalimat dasar bila gagal. |
| Hasil SLM kosong | Model gagal dimuat atau `device_map` tidak cocok. | Periksa VRAM/RAM dan versi `transformers`. |
| Notebook gagal di luar Kaggle | Path absolut Kaggle tidak tersedia. | Ubah `DATA_DIR`, `AUDIO_DIR`, `CSV_PATH`, dan `OUTPUT_DIR`. |

---

## Sitasi

Jika Anda menggunakan kode atau hasil penelitian ini, silakan sitasi skripsi berikut:

```bibtex
@thesis{zuhro2026ghunnah,
  author      = {Azhar Zuhro},
  title       = {Integrasi Small Language Model dengan Model Audio untuk
                 Asisten Penilaian Bacaan Tahsin Qiroah},
  type        = {Skripsi},
  institution = {Universitas Darussalam Gontor},
  address     = {Ponorogo, Indonesia},
  year        = {2026},
  note        = {NIM 442023611003}
}
```

---

## Lisensi

Proyek ini dilisensikan di bawah **MIT License**. Lihat berkas [LICENSE](LICENSE) untuk teks lengkap.

Copyright (c) 2026 Azhar Zuhro.
