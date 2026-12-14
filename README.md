# Jejak Belanja — Analisis & Prediksi Niat Beli

Aplikasi web interaktif bertema Maroon untuk menganalisis perilaku pengunjung toko daring dan memprediksi peluang pembelian menggunakan **Random Forest** dan **SMOTE**.

**Oleh:** Zika Dwi Alya Putri

## Cara Menjalankan

Ekstrak ZIP ke folder baru, buka di VS Code, lalu jalankan:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika PowerShell menolak aktivasi environment, jalankan terlebih dahulu:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Buka alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`).
