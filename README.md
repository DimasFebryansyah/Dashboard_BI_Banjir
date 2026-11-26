# Dashboard BI Banjir Majemuk Jabodetabek

Dashboard web interaktif (Streamlit + Plotly) untuk proyek
**Jabodetabek Compound Flood BI & Early Warning System** (58 kecamatan di Jakarta Utara,
Tangerang, dan Bekasi; Januari 2022 – Desember 2024). Struktur dan gaya mengikuti
Dashboard-bi-karhutla.

## Tab
1. **Ringkasan & Tren** — KPI, tren bulanan hujan vs banjir, peringkat kecamatan, perbandingan musim.
2. **Peta & Wilayah** — peta kecamatan, ringkasan kab/kota, tutupan lahan, elevasi vs risiko.
3. **Pemicu Banjir Majemuk** — hujan lokal vs banjir rob vs compound flood, indeks hujan/pasang laut, peta panas musiman.
4. **Kerentanan & Anomali** — klaster K-Means (4 tingkat) dan deteksi anomali Isolation Forest.
5. **Prediksi Risiko** — metrik model Two-Stage Random Forest, matriks kebingungan, distribusi probabilitas.
6. **Peringatan Dini** — level Awas/Siaga/Waspada/Normal dari probabilitas model, ranking kecamatan, kalender risiko.

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Memperbarui data
Data mart (`streamlit_data/*.csv`) dibangun dari ekspor `data/exports/powerbi/` proyek sumber:
```bash
python scripts/build_marts.py --src /path/ke/jabodetabek-compound-flood-bi-main/data/exports/powerbi
```

## Deploy
Push folder ini ke GitHub, lalu hubungkan ke Streamlit Community Cloud dengan file utama `app.py`.

## Catatan
- Prediksi model hanya mencakup data uji wilayah dataran rendah (elevasi ≤ 15 m), 245 baris dengan 6 kejadian banjir, sehingga metrik tidak stabil.
- Klaster kerentanan dihitung dari seluruh periode dan tidak mengikuti filter tahun.
