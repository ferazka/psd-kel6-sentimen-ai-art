# Deploy Aplikasi Analisis Sentimen (PSD Kelompok 6)

Folder ini berisi aplikasi web interaktif berbasis **Streamlit** untuk model analisis sentimen komentar YouTube (*Generative AI dalam Seni 2D*).

## Isi Folder
- `app.py` : Aplikasi web Streamlit (prediksi komentar tunggal, batch CSV, dan ringkasan hasil penelitian).
- `models.joblib` : Model terlatih (`Linear SVM`, `Multinomial Naive Bayes`, dan `Complement Naive Bayes` beserta `TfidfVectorizer`).
- `requirements.txt` : Daftar dependensi Python untuk deployment.

## Menjalankan di Localhost
Dari root folder `PSD`:
```powershell
c:\Users\cacifa\PSD\.venv\Scripts\streamlit.exe run deploy/app.py
```

## Cara Deploy Online Gratis (Streamlit Community Cloud)
1. Upload folder proyek ini (atau minimal folder `deploy/`) ke repositori **GitHub**.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub.
3. Klik **New app**, pilih repositori Anda, lalu isi **Main file path** dengan `deploy/app.py` (atau `app.py` jika hanya folder `deploy/` yang di-upload).
4. Klik **Deploy** dan tunggu 2-4 menit hingga URL publik aktif.
