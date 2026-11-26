"""Membangun data mart CSV untuk dashboard Streamlit dari ekspor proyek
jabodetabek-compound-flood-bi (data/exports/powerbi/).

Jalankan dari root repositori dashboard:
    python scripts/build_marts.py --src /path/ke/jabodetabek-compound-flood-bi-main/data/exports/powerbi
"""
import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "streamlit_data"


def main(src: Path) -> None:
    OUT.mkdir(exist_ok=True)
    fact = pd.read_csv(src / "fact_compound_flood_observations.csv")
    loc = pd.read_csv(src / "dim_location.csv")
    tim = pd.read_csv(src / "dim_time.csv")
    pred = pd.read_csv(src / "analytics_ml_predictions.csv")
    clus = pd.read_csv(src / "analytics_vulnerability_clusters.csv")
    anom = pd.read_csv(src / "analytics_anomaly_logs.csv")

    # Mart observasi: fakta + dimensi lokasi + dimensi waktu + flag anomali
    obs = (
        fact.drop(columns=["year", "map_image", "alasan_kategori"])
        .merge(loc.drop(columns=["NAME_3_clean"]), on="location_id", how="left")
        .merge(tim[["time_id", "month", "month_name", "quarter", "season"]], on="time_id", how="left")
        .merge(anom[["observation_id", "anomaly_score", "is_anomaly", "anomaly_feature"]],
               on="observation_id", how="left")
    )
    obs["year"] = obs["time_id"] // 100
    obs["periode"] = pd.to_datetime(obs["year"].astype(str) + "-" + obs["month"].astype(str).str.zfill(2) + "-01")
    obs["kabupaten_kota"] = obs["kabupaten_kota"].str.title()
    obs["kecamatan"] = obs["kecamatan"].str.title()
    obs.to_csv(OUT / "mart_observasi.csv", index=False)

    # Mart prediksi (hanya data uji model; wilayah elevasi <= 15 m)
    p = (
        pred.merge(loc[["location_id", "kabupaten_kota", "kecamatan", "lat", "long", "is_coastal_zone"]], on="location_id", how="left")
        .merge(tim[["time_id", "year", "month", "month_name", "season"]], on="time_id", how="left")
    )
    p["kabupaten_kota"] = p["kabupaten_kota"].str.title()
    p["kecamatan"] = p["kecamatan"].str.title()
    p.to_csv(OUT / "mart_prediksi.csv", index=False)

    # Mart klaster kerentanan
    c = clus.merge(loc[["location_id", "kabupaten_kota", "kecamatan", "lat", "long", "landcover_class", "is_coastal_zone"]],
                   on="location_id", how="left")
    c["kabupaten_kota"] = c["kabupaten_kota"].str.title()
    c["kecamatan"] = c["kecamatan"].str.title()
    c.to_csv(OUT / "mart_klaster.csv", index=False)
    print("Selesai:", [f.name for f in OUT.glob("*.csv")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    main(ap.parse_args().src)
