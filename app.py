from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA
# ==============================================================================
st.set_page_config(
    page_title="Dashboard BI Banjir Majemuk Jabodetabek",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_BLUE = "#1F5F8B"
ACCENT_BLUE = "#2E86AB"
ALERT_RED = "#C84B31"
WARN_AMBER = "#F2C14E"
NEUTRAL_GRAY = "#95A5A6"

TRIGGER_COLORS = {
    "0 - Aman": NEUTRAL_GRAY,
    "1 - Hujan Lokal": WARN_AMBER,
    "2 - Banjir Rob": ACCENT_BLUE,
    "3 - Compound Flood": ALERT_RED,
}
TIER_ORDER = ["Rendah", "Sedang", "Tinggi", "Sangat Tinggi"]
TIER_COLORS = {
    "Rendah": "#7FB069",
    "Sedang": WARN_AMBER,
    "Tinggi": "#E07A3F",
    "Sangat Tinggi": ALERT_RED,
}
BULAN = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
         7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"}

st.markdown(
    """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1, h2, h3 { font-weight: 700; }
    div[data-testid="stMetric"],
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #FFFFFF !important;
    }
    div[data-testid="stMetric"] {
        background-color: #1E2124;
        border: 1px solid #2E86AB;
        border-left: 4px solid #2E86AB;
        padding: 12px 16px;
        border-radius: 6px;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #A3A8B8 !important;
    }
    @media (max-width: 1200px) {
        div[data-testid="stMetric"] {
            padding: 10px;
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
            font-size: 0.75rem;
            line-height: 1.2;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-size: 1.35rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# LOAD DATA MART (CACHED UNTUK PERFORMA CEPAT)
# ==============================================================================
DATA_DIR = Path(__file__).resolve().parent / "streamlit_data"


@st.cache_data
def load_all_data():
    obs = pd.read_csv(DATA_DIR / "mart_observasi.csv", parse_dates=["periode"])
    pred = pd.read_csv(DATA_DIR / "mart_prediksi.csv")
    clus = pd.read_csv(DATA_DIR / "mart_klaster.csv")
    obs["is_anomaly"] = obs["is_anomaly"].astype(bool)
    obs["zona"] = np.where(obs["is_coastal_zone"].astype(bool), "Pesisir", "Non-pesisir")
    clus["zona"] = np.where(clus["is_coastal_zone"].astype(bool), "Pesisir", "Non-pesisir")
    pred["zona"] = np.where(pred["is_coastal_zone"].astype(bool), "Pesisir", "Non-pesisir")
    return obs, pred, clus


def show_visual_guide(title, terms):
    with st.expander(f"Panduan membaca: {title}"):
        st.table(pd.DataFrame(terms, columns=["Istilah / elemen", "Penjelasan"]))


def style_fig(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


try:
    df_obs, df_pred, df_clus = load_all_data()
except Exception as e:
    st.error(
        f"Gagal memuat data dari folder '{DATA_DIR}/'. Pastikan file mart_*.csv tersedia "
        f"(jalankan scripts/build_marts.py). Detail: {e}"
    )
    st.stop()

# ==============================================================================
# SIDEBAR FILTER GLOBAL
# ==============================================================================
st.sidebar.title("Filter Data")
tahun_list = sorted(df_obs["year"].unique().tolist())
tahun_range = st.sidebar.select_slider(
    "Rentang tahun", options=tahun_list, value=(min(tahun_list), max(tahun_list))
)
kab_list = ["Semua Wilayah"] + sorted(df_obs["kabupaten_kota"].dropna().unique().tolist())
selected_kab = st.sidebar.selectbox("Kabupaten / Kota", kab_list)
musim_list = ["Semua Musim"] + sorted(df_obs["season"].dropna().unique().tolist())
selected_musim = st.sidebar.selectbox("Musim", musim_list)
zona_list = ["Semua Zona", "Pesisir", "Non-pesisir"]
selected_zona = st.sidebar.selectbox("Zona wilayah", zona_list)
st.sidebar.caption(
    "Data mencakup 58 kecamatan di Jakarta Utara, Tangerang, dan Bekasi selama 36 bulan "
    "(Januari 2022 – Desember 2024). Zona pesisir mengikuti penanda is_coastal_zone pada data."
)


def apply_filters(data):
    m = (data["year"] >= tahun_range[0]) & (data["year"] <= tahun_range[1])
    if selected_kab != "Semua Wilayah":
        m &= data["kabupaten_kota"] == selected_kab
    if selected_musim != "Semua Musim" and "season" in data.columns:
        m &= data["season"] == selected_musim
    if selected_zona != "Semua Zona" and "zona" in data.columns:
        m &= data["zona"] == selected_zona
    return data[m].copy()


df = apply_filters(df_obs)
df_p = apply_filters(df_pred)
df_c = df_clus[
    ((df_clus["kabupaten_kota"] == selected_kab) | (selected_kab == "Semua Wilayah"))
    & ((df_clus["zona"] == selected_zona) | (selected_zona == "Semua Zona"))
].copy()

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("Dashboard Banjir Majemuk Jabodetabek: Hujan, Pasang Laut, Kerentanan, dan Prediksi Risiko")
st.caption(
    "Atur rentang tahun, wilayah, musim, dan zona melalui filter di sebelah kiri untuk menyesuaikan analisis."
)

if df.empty:
    st.warning("Tidak ada data untuk kombinasi filter yang dipilih. Ubah filter di sidebar.")
    st.stop()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Ringkasan & Tren",
    "2. Peta & Wilayah",
    "3. Pemicu Banjir Majemuk",
    "4. Kerentanan & Anomali",
    "5. Prediksi Risiko",
    "6. Peringatan Dini",
])

# ==============================================================================
# TAB 1: RINGKASAN & TREN
# ==============================================================================
with tab1:
    n_obs = len(df)
    n_banjir = int(df["banjir"].sum())
    n_compound = int((df["trigger_label"] == 3).sum())
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Observasi", f"{n_obs:,}")
    c2.metric("Banjir", f"{n_banjir:,}")
    c3.metric("% Banjir", f"{n_banjir / n_obs * 100:.1f}%")
    c4.metric("Compound", f"{n_compound:,}")
    c5.metric("Skor risiko", f"{df['compound_risk_score'].mean():.2f}")

    # --- Temuan utama (dihitung dinamis dari filter aktif) ---
    if n_banjir > 0:
        fl = df[df["banjir"] == 1]
        share_comp = n_compound / n_banjir * 100
        share_pesisir = (fl["zona"] == "Pesisir").mean() * 100
        top_kec = fl.groupby("kecamatan")["banjir"].sum().sort_values(ascending=False)
        bln_top = fl.groupby("month")["banjir"].sum().idxmax()
        st.info(
            f"**Temuan utama (sesuai filter):** {share_comp:.0f}% kejadian banjir adalah compound flood "
            f"(hujan tinggi bersamaan pasang laut tinggi); {share_pesisir:.0f}% terjadi di zona pesisir. "
            f"Kecamatan terbanyak: **{top_kec.index[0]}** ({int(top_kec.iloc[0])} kejadian). "
            f"Bulan paling sering banjir: **{BULAN[int(bln_top)]}**."
        )
    else:
        st.info("Tidak ada kejadian banjir pada filter yang dipilih.")
    show_visual_guide("angka ringkasan", [
        ("Observasi", "Satu baris data berisi satu kecamatan pada satu bulan."),
        ("Kejadian banjir", "Jumlah observasi kecamatan-bulan yang tercatat banjir (banjir = 1)."),
        ("Compound flood", "Banjir yang dipicu bersamaan oleh hujan tinggi dan pasang laut tinggi (label pemicu 3)."),
        ("Skor risiko majemuk", "Gabungan indeks hujan dan indeks pasang laut. Nilai yang lebih tinggi menunjukkan gabungan kondisi pemicu yang lebih kuat."),
    ])

    st.markdown("---")
    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        st.subheader("Tren curah hujan dan jumlah kejadian banjir per bulan")
        tren = df.groupby("periode", as_index=False).agg(
            banjir=("banjir", "sum"),
            hujan=("avg_rainfall", "mean"),
        )
        fig_t = make_subplots(specs=[[{"secondary_y": True}]])
        fig_t.add_trace(
            go.Bar(x=tren["periode"], y=tren["banjir"], name="Kejadian banjir",
                   marker_color=ACCENT_BLUE, opacity=0.8),
            secondary_y=False,
        )
        fig_t.add_trace(
            go.Scatter(x=tren["periode"], y=tren["hujan"], name="Rata-rata curah hujan",
                       line=dict(color=WARN_AMBER, width=2.5)),
            secondary_y=True,
        )
        style_fig(fig_t, 400)
        fig_t.update_layout(legend=dict(orientation="h", y=1.12))
        fig_t.update_yaxes(title_text="Jumlah kejadian banjir", secondary_y=False)
        fig_t.update_yaxes(title_text="Curah hujan rata-rata", secondary_y=True)
        st.plotly_chart(fig_t, width="stretch")
        show_visual_guide("tren bulanan", [
            ("Sumbu mendatar", "Bulan dan tahun pengamatan."),
            ("Batang biru", "Jumlah kecamatan yang mengalami banjir pada bulan tersebut."),
            ("Garis kuning", "Rata-rata curah hujan semua kecamatan pada bulan tersebut."),
            ("Cara membaca", "Lihat apakah lonjakan banjir bertepatan dengan hujan tinggi. Banjir yang terjadi saat hujan rata-rata tidak terlalu tinggi bisa dipengaruhi pasang laut atau faktor lokal."),
        ])

    with col_right:
        st.subheader("10 kecamatan dengan kejadian banjir terbanyak")
        top10 = (
            df.groupby(["kecamatan", "kabupaten_kota"], as_index=False)["banjir"].sum()
            .sort_values("banjir").tail(10)
        )
        fig_b = px.bar(
            top10, x="banjir", y="kecamatan", orientation="h", color="kabupaten_kota",
            labels={"banjir": "Kejadian banjir", "kecamatan": "Kecamatan", "kabupaten_kota": "Kab/Kota"},
            template="plotly_dark",
        )
        style_fig(fig_b, 400)
        st.plotly_chart(fig_b, width="stretch")
        show_visual_guide("peringkat kecamatan", [
            ("Panjang batang", "Jumlah bulan kecamatan tersebut tercatat banjir pada filter yang dipilih."),
            ("Warna", "Kabupaten atau kota tempat kecamatan berada."),
            ("Catatan", "Peringkat memakai jumlah kejadian, bukan luas atau kedalaman genangan."),
        ])

    st.markdown("---")
    st.subheader("Kejadian banjir menurut musim dan tahun")
    ms = df.groupby(["year", "season"], as_index=False)["banjir"].sum()
    fig_s = px.bar(
        ms, x="year", y="banjir", color="season", barmode="group",
        labels={"year": "Tahun", "banjir": "Kejadian banjir", "season": "Musim"},
        color_discrete_map={"Musim Hujan": ACCENT_BLUE, "Musim Kemarau": WARN_AMBER},
        template="plotly_dark",
    )
    fig_s.update_xaxes(type="category")
    style_fig(fig_s, 340)
    st.plotly_chart(fig_s, width="stretch")
    show_visual_guide("perbandingan musim", [
        ("Kelompok batang", "Setiap tahun dibagi menurut musim hujan dan musim kemarau."),
        ("Cara membaca", "Batang musim hujan yang jauh lebih tinggi menunjukkan banjir terkonsentrasi di musim hujan."),
    ])

# ==============================================================================
# TAB 2: PETA & WILAYAH
# ==============================================================================
with tab2:
    st.subheader("Peta kecamatan: kejadian banjir dan skor risiko")
    geo = df.groupby(["kecamatan", "kabupaten_kota", "lat", "long", "zona"], as_index=False).agg(
        banjir=("banjir", "sum"),
        compound=("trigger_label", lambda s: int((s == 3).sum())),
        risiko=("compound_risk_score", "mean"),
        elevasi=("elevation", "first"),
    )
    geo["ukuran"] = geo["banjir"] + 1
    fig_m = px.scatter_map(
        geo, lat="lat", lon="long", size="ukuran", color="risiko",
        hover_name="kecamatan",
        hover_data={"kabupaten_kota": True, "banjir": True, "compound": True,
                    "risiko": ":.2f", "elevasi": ":.1f", "ukuran": False, "lat": False, "long": False},
        color_continuous_scale="YlOrRd", size_max=28, zoom=8.3,
        center=dict(lat=geo["lat"].mean(), lon=geo["long"].mean()),
        map_style="carto-darkmatter",
        labels={"risiko": "Skor risiko", "banjir": "Kejadian banjir", "compound": "Compound flood",
                "elevasi": "Elevasi (m)", "kabupaten_kota": "Kab/Kota"},
    )
    fig_m.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_m, width="stretch")
    show_visual_guide("peta kecamatan", [
        ("Titik", "Satu kecamatan."),
        ("Ukuran titik", "Semakin besar, semakin banyak kejadian banjir."),
        ("Warna", "Rata-rata skor risiko majemuk; merah tua berarti risiko lebih tinggi."),
        ("Arahkan kursor", "Menampilkan kabupaten/kota, jumlah banjir, compound flood, dan elevasi."),
    ])

    st.markdown("---")
    cl, cr = st.columns(2)
    with cl:
        st.subheader("Ringkasan per kabupaten / kota")
        kab = df.groupby("kabupaten_kota", as_index=False).agg(
            kecamatan=("kecamatan", "nunique"),
            observasi=("observation_id", "count"),
            banjir=("banjir", "sum"),
            compound=("trigger_label", lambda s: int((s == 3).sum())),
            risiko=("compound_risk_score", "mean"),
        )
        kab["persen_banjir"] = (kab["banjir"] / kab["observasi"] * 100).round(2)
        kab["risiko"] = kab["risiko"].round(2)
        kab = kab.rename(columns={
            "kabupaten_kota": "Kab/Kota", "kecamatan": "Kecamatan", "observasi": "Observasi",
            "banjir": "Banjir", "compound": "Compound flood",
            "risiko": "Skor risiko rata-rata", "persen_banjir": "% bulan banjir",
        })
        st.dataframe(kab, width="stretch", hide_index=True)
        show_visual_guide("tabel wilayah", [
            ("% bulan banjir", "Persentase observasi kecamatan-bulan yang tercatat banjir."),
            ("Skor risiko rata-rata", "Rata-rata skor risiko majemuk seluruh observasi di wilayah itu."),
        ])
    with cr:
        st.subheader("Kejadian banjir menurut tutupan lahan")
        lc = df.groupby("landcover_class", as_index=False).agg(
            banjir=("banjir", "sum"), observasi=("observation_id", "count"))
        lc["persen"] = lc["banjir"] / lc["observasi"] * 100
        fig_lc = px.bar(
            lc.sort_values("persen"), x="persen", y="landcover_class", orientation="h",
            labels={"persen": "% bulan banjir", "landcover_class": "Tutupan lahan"},
            color_discrete_sequence=[PRIMARY_BLUE], template="plotly_dark",
            hover_data={"banjir": True, "observasi": True},
        )
        style_fig(fig_lc, 300)
        st.plotly_chart(fig_lc, width="stretch")
        show_visual_guide("tutupan lahan", [
            ("Panjang batang", "Persentase observasi pada jenis lahan tersebut yang mengalami banjir."),
            ("Catatan", "Jenis lahan dengan sedikit observasi (misalnya perairan) bisa menghasilkan persentase yang tidak stabil."),
        ])

    st.subheader("Elevasi dan skor risiko tiap kecamatan")
    fig_el = px.scatter(
        geo, x="elevasi", y="risiko", size="ukuran", color="kabupaten_kota",
        hover_name="kecamatan", size_max=22,
        labels={"elevasi": "Elevasi (m)", "risiko": "Skor risiko rata-rata", "kabupaten_kota": "Kab/Kota"},
        template="plotly_dark",
    )
    style_fig(fig_el, 380)
    st.plotly_chart(fig_el, width="stretch")
    show_visual_guide("elevasi dan risiko", [
        ("Sumbu mendatar", "Ketinggian kecamatan dari permukaan laut."),
        ("Sumbu tegak", "Rata-rata skor risiko majemuk."),
        ("Ukuran titik", "Jumlah kejadian banjir."),
        ("Cara membaca", "Lihat apakah kecamatan dataran rendah cenderung berada di posisi risiko dan banjir yang lebih tinggi."),
    ])

# ==============================================================================
# TAB 3: PEMICU BANJIR MAJEMUK
# ==============================================================================
with tab3:
    st.subheader("Hujan lokal, pasang laut, dan compound flood")
    flood = df[df["banjir"] == 1]
    t1, t2, t3 = st.columns(3)
    for col, label in zip((t1, t2, t3), ["1 - Hujan Lokal", "2 - Banjir Rob", "3 - Compound Flood"]):
        col.metric(label.split(" - ")[1], f"{int((flood['trigger_desc'] == label).sum()):,}")
    trig = flood["trigger_desc"].value_counts().reindex(
        ["1 - Hujan Lokal", "2 - Banjir Rob", "3 - Compound Flood"]).fillna(0).reset_index()
    trig.columns = ["pemicu", "jumlah"]
    if trig["jumlah"].sum() > 0:
        fig_tr = px.pie(trig, names="pemicu", values="jumlah", hole=0.55, color="pemicu",
                        color_discrete_map=TRIGGER_COLORS, template="plotly_dark")
        style_fig(fig_tr, 300)
        st.plotly_chart(fig_tr, width="stretch")
        st.caption("Proporsi pemicu dari seluruh kejadian banjir pada filter aktif. "
                   "Jumlah hujan lokal dan rob sangat kecil, jadi bandingkan dengan hati-hati.")
    show_visual_guide("jenis pemicu", [
        ("Hujan Lokal", "Banjir dengan pemicu utama hujan tinggi di wilayah itu."),
        ("Banjir Rob", "Banjir dengan pemicu utama pasang laut tinggi."),
        ("Compound Flood", "Hujan tinggi dan pasang laut tinggi terjadi bersamaan sehingga drainase sulit mengalir ke laut."),
        ("Angka di atas", "Dihitung hanya dari observasi yang tercatat banjir pada filter yang dipilih."),
    ])

    st.markdown("---")
    cl, cr = st.columns([1.3, 1])
    with cl:
        st.subheader("Compound flood pada kombinasi hujan dan pasang")
        quadrant_data = df.assign(
            hujan_kategori=np.where(df["rain_index"] >= 1, "Hujan tinggi", "Hujan rendah"),
            pasang_kategori=np.where(df["sea_index"] >= 1, "Pasang tinggi", "Pasang rendah"),
        )
        hujan_order = ["Hujan rendah", "Hujan tinggi"]
        pasang_order = ["Pasang rendah", "Pasang tinggi"]
        quadrant = (
            quadrant_data.groupby(["hujan_kategori", "pasang_kategori"], as_index=False)
            .agg(
                observasi=("observation_id", "count"),
                banjir=("banjir", "sum"),
                compound=("trigger_label", lambda s: int((s == 3).sum())),
            )
        )
        all_quadrants = pd.MultiIndex.from_product(
            [hujan_order, pasang_order],
            names=["hujan_kategori", "pasang_kategori"],
        )
        quadrant = (
            quadrant.set_index(["hujan_kategori", "pasang_kategori"])
            .reindex(all_quadrants, fill_value=0)
            .reset_index()
        )
        quadrant["compound_rate"] = np.where(
            quadrant["observasi"] > 0,
            quadrant["compound"] / quadrant["observasi"] * 100,
            np.nan,
        )
        rates = quadrant.pivot(
            index="hujan_kategori", columns="pasang_kategori", values="compound_rate"
        ).reindex(index=hujan_order, columns=pasang_order)
        observation_counts = quadrant.pivot(
            index="hujan_kategori", columns="pasang_kategori", values="observasi"
        ).reindex(index=hujan_order, columns=pasang_order)
        flood_counts = quadrant.pivot(
            index="hujan_kategori", columns="pasang_kategori", values="banjir"
        ).reindex(index=hujan_order, columns=pasang_order)
        compound_counts = quadrant.pivot(
            index="hujan_kategori", columns="pasang_kategori", values="compound"
        ).reindex(index=hujan_order, columns=pasang_order)
        customdata = np.stack(
            [observation_counts.to_numpy(), flood_counts.to_numpy(), compound_counts.to_numpy()],
            axis=-1,
        )
        fig_matrix = go.Figure(
            go.Heatmap(
                z=rates.to_numpy(),
                x=pasang_order,
                y=hujan_order,
                zmin=0,
                zmax=max(float(np.nanmax(rates.to_numpy())), 1.0),
                colorscale="YlOrRd",
                xgap=6,
                ygap=6,
                customdata=customdata,
                colorbar=dict(title="Compound (%)", ticksuffix="%"),
                hovertemplate=(
                    "%{y}<br>%{x}<br>Observasi: %{customdata[0]:.0f}"
                    "<br>Semua banjir: %{customdata[1]:.0f}"
                    "<br>Compound flood: %{customdata[2]:.0f}"
                    "<br>Compound per observasi: %{z:.1f}%<extra></extra>"
                ),
            )
        )
        for hujan_kelas in hujan_order:
            for pasang_kelas in pasang_order:
                rate = rates.loc[hujan_kelas, pasang_kelas]
                if pd.notna(rate):
                    fig_matrix.add_annotation(
                        x=pasang_kelas,
                        y=hujan_kelas,
                        text=f"{rate:.1f}%",
                        showarrow=False,
                        font=dict(
                            size=17,
                            color="#ffffff" if rate >= 5 else "#263238",
                        ),
                    )
        fig_matrix.update_xaxes(title_text="Kondisi pasang")
        fig_matrix.update_yaxes(title_text="Kondisi hujan")
        style_fig(fig_matrix, 380)
        st.plotly_chart(fig_matrix, width="stretch")
        total_compound = int(quadrant["compound"].sum())
        high_high = quadrant[
            (quadrant["hujan_kategori"] == "Hujan tinggi")
            & (quadrant["pasang_kategori"] == "Pasang tinggi")
        ].iloc[0]
        high_high_count = int(high_high["compound"])
        high_high_observations = int(high_high["observasi"])
        if high_high_observations:
            share_of_compound = (
                high_high_count / total_compound if total_compound else 0.0
            )
            st.info(
                f"Contoh kotak kanan atas: {high_high_count} dari "
                f"{high_high_observations:,} observasi dengan hujan dan pasang tinggi "
                f"tercatat sebagai compound flood ({high_high['compound_rate']:.1f}%). "
                f"Ini mencakup {share_of_compound:.0%} dari {total_compound} "
                "compound flood pada filter saat ini."
            )
        else:
            st.info("Belum ada observasi dengan hujan dan pasang sama-sama tinggi pada filter ini.")
        st.caption(
            "Setiap kotak menunjukkan persentase observasi dalam kombinasi itu yang tercatat "
            "sebagai compound flood. Warna lebih gelap berarti persentasenya lebih tinggi."
        )
        show_visual_guide("matriks kombinasi indeks", [
            ("Hujan/pasang rendah", "Nilai indeks di bawah 1, yaitu di bawah ambang tinggi yang dipakai analisis."),
            ("Hujan/pasang tinggi", "Nilai indeks 1 atau lebih, sesuai batas kategori tinggi yang dipakai dalam analisis ini."),
            ("Angka di kotak", "Persentase observasi di kondisi tersebut yang tercatat sebagai compound flood; bukan peluang banjir besok."),
            ("Warna", "Warna gelap menandakan persentase lebih tinggi. Arahkan kursor ke kotak untuk melihat jumlah observasi dan kejadian."),
        ])
    with cr:
        st.subheader("Jumlah compound flood per kabupaten/kota")
        wilayah = (
            df.groupby("kabupaten_kota", as_index=False)
            .agg(
                observasi=("observation_id", "count"),
                banjir=("banjir", "sum"),
                compound=("trigger_label", lambda s: int((s == 3).sum())),
            )
            .sort_values("compound", ascending=False)
        )
        total_compound = int(wilayah["compound"].sum())
        wilayah["bagian"] = (
            wilayah["compound"] / total_compound if total_compound else 0.0
        )
        wilayah["label"] = wilayah.apply(
            lambda row: f"{int(row['compound'])} ({row['bagian']:.0%})", axis=1
        )
        fig_wilayah = px.bar(
            wilayah,
            x="compound",
            y="kabupaten_kota",
            text="label",
            orientation="h",
            labels={
                "compound": "Kejadian compound flood",
                "kabupaten_kota": "Kabupaten / Kota",
            },
            hover_data={
                "observasi": True,
                "banjir": True,
                "bagian": ":.1%",
                "label": False,
            },
            color_discrete_sequence=[ALERT_RED],
            template="plotly_dark",
        )
        fig_wilayah.update_traces(
            textposition="outside", textfont_color="#263238", cliponaxis=False
        )
        fig_wilayah.update_xaxes(
            range=[0, max(int(wilayah["compound"].max()) * 1.25, 1)],
            dtick=max(int(wilayah["compound"].max()) // 5, 1),
        )
        fig_wilayah.update_yaxes(autorange="reversed")
        style_fig(fig_wilayah, 380)
        st.plotly_chart(fig_wilayah, width="stretch")
        if total_compound:
            top_wilayah = wilayah.iloc[0]
            st.info(
                f"{top_wilayah['kabupaten_kota']} mencatat {int(top_wilayah['compound'])} "
                f"dari {total_compound} kejadian compound flood ({top_wilayah['bagian']:.0%}) "
                "pada filter ini."
            )
        else:
            st.info("Tidak ada kejadian compound flood pada filter yang dipilih.")
        st.caption(
            "Angka di ujung batang adalah jumlah kejadian; angka dalam kurung adalah bagian "
            "wilayah itu dari seluruh compound flood pada filter saat ini."
        )
    with st.container(border=True):
        st.subheader("Cara membaca kedua visual")
        st.markdown(
            "1. **Lihat kotak di kiri:** baris menunjukkan kondisi hujan, kolom menunjukkan "
            "kondisi pasang. Kotak kanan atas berarti hujan tinggi dan pasang tinggi. "
            "Nilai indeks **1 atau lebih** masuk kategori tinggi dalam analisis ini.\n"
            "2. **Baca persentase dalam kotak:** persentase itu dihitung dari observasi pada "
            "kombinasi tersebut. Contoh, 10% berarti sekitar 10 dari setiap 100 observasi "
            "dengan kondisi itu tercatat sebagai compound flood. Ini ringkasan data historis, "
            "bukan ramalan atau peluang untuk hari berikutnya.\n"
            "3. **Lihat batang di kanan:** jumlah kejadian ditampilkan per kabupaten/kota. "
            "Persentase dalam kurung adalah bagian wilayah itu dari semua compound flood "
            "yang terlihat setelah filter dipilih—bukan persentase risiko wilayah.\n"
            "4. **Periksa filter di sebelah kiri:** tahun, wilayah, musim, dan zona mengubah "
            "angka pada kedua visual. Bandingkan visual hanya jika filter yang dipakai sama."
        )
        st.caption(
            "Indeks adalah ukuran relatif dalam data, bukan curah hujan (mm) atau tinggi pasang "
            "(cm). Hubungan yang terlihat tidak membuktikan bahwa satu faktor sendirian "
            "menyebabkan banjir."
        )
        show_visual_guide("peringkat wilayah compound flood", [
            ("Batang", "Jumlah observasi kecamatan-bulan yang berlabel compound flood."),
            ("Persentase", "Bagian kejadian compound flood di kabupaten/kota itu dari total pada filter aktif."),
            ("Arahkan kursor", "Menampilkan jumlah observasi dan seluruh kejadian banjir di wilayah tersebut."),
        ])

    st.markdown("---")
    st.subheader("Tinggi muka laut maksimum dan jumlah kejadian banjir")
    ml = df.groupby("periode", as_index=False).agg(
        muka_laut=("sea_level_max", "max"), banjir=("banjir", "sum"), compound=("trigger_label", lambda s: int((s == 3).sum())))
    fig_sl = make_subplots(specs=[[{"secondary_y": True}]])
    fig_sl.add_trace(go.Scatter(x=ml["periode"], y=ml["muka_laut"], name="Muka laut maksimum",
                                line=dict(color=ACCENT_BLUE, width=2.5)), secondary_y=False)
    fig_sl.add_trace(go.Bar(x=ml["periode"], y=ml["compound"], name="Compound flood",
                            marker_color=ALERT_RED, opacity=0.7), secondary_y=True)
    style_fig(fig_sl, 360)
    fig_sl.update_layout(legend=dict(orientation="h", y=1.12))
    fig_sl.update_yaxes(title_text="Muka laut maksimum", secondary_y=False)
    fig_sl.update_yaxes(title_text="Kejadian compound flood", secondary_y=True)
    st.plotly_chart(fig_sl, width="stretch")
    show_visual_guide("muka laut dan compound flood", [
        ("Garis biru", "Nilai tertinggi tinggi muka laut pada bulan tersebut."),
        ("Batang merah", "Jumlah kecamatan yang mengalami compound flood."),
        ("Cara membaca", "Perhatikan bulan ketika batang merah muncul: apakah muka laut sedang tinggi bersamaan dengan hujan lebat."),
    ])

# ==============================================================================
# TAB 4: KERENTANAN & ANOMALI
# ==============================================================================
with tab4:
    st.subheader("Klaster kerentanan wilayah (K-Means, 4 tingkat)")
    st.caption("Bagian klaster memakai seluruh periode 2022-2024: filter tahun dan musim tidak berlaku, "
               "hanya filter wilayah dan zona.")
    if df_c.empty:
        st.info("Tidak ada data klaster untuk filter yang dipilih.")
    else:
        k_cols = st.columns(4)
        for col, tier in zip(k_cols, TIER_ORDER):
            col.metric(f"Kecamatan {tier}", f"{int((df_c['vulnerability_tier'] == tier).sum())}")
        show_visual_guide("tingkat kerentanan", [
            ("Klaster", "Pengelompokan kecamatan yang punya karakter mirip: elevasi, kemiringan, vegetasi, curah hujan, skor risiko, dan jumlah banjir."),
            ("Tingkat kerentanan", "Label Rendah sampai Sangat Tinggi yang diberikan pada tiap klaster oleh proyek sumber."),
            ("Catatan", "Klaster dihitung dari seluruh periode 2022–2024 dan tidak berubah mengikuti filter tahun. Hanya filter wilayah dan zona yang berlaku."),
        ])
        if "silhouette_score" in df_c.columns:
            st.caption(f"Kualitas klaster (silhouette score): {df_c['silhouette_score'].iloc[0]:.2f}. "
                       "Nilai mendekati 0 berarti pemisahan antarklaster tidak tegas.")
        cl, cr = st.columns([1.3, 1])
        with cl:
            fig_cm = px.scatter_map(
                df_c, lat="lat", lon="long", color="vulnerability_tier",
                category_orders={"vulnerability_tier": TIER_ORDER}, color_discrete_map=TIER_COLORS,
                hover_name="kecamatan",
                hover_data={"kabupaten_kota": True, "elevation": ":.1f", "total_banjir": True,
                            "lat": False, "long": False},
                zoom=8.3, center=dict(lat=df_c["lat"].mean(), lon=df_c["long"].mean()),
                map_style="carto-darkmatter",
                labels={"vulnerability_tier": "Tingkat", "elevation": "Elevasi (m)", "total_banjir": "Total banjir",
                        "kabupaten_kota": "Kab/Kota"},
            )
            fig_cm.update_traces(marker=dict(size=13))
            fig_cm.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cm, width="stretch")
            show_visual_guide("peta kerentanan", [
                ("Warna titik", "Tingkat kerentanan kecamatan."),
                ("Arahkan kursor", "Menampilkan elevasi dan total kejadian banjir selama 2022–2024."),
            ])
        with cr:
            st.markdown("**Profil rata-rata tiap tingkat**")
            prof = df_c.groupby("vulnerability_tier").agg(
                kecamatan=("kecamatan", "count"),
                elevasi=("elevation", "mean"),
                hujan=("avg_rainfall_mean", "mean"),
                risiko=("compound_risk_score_mean", "mean"),
                banjir=("total_banjir", "sum"),
            ).reindex(TIER_ORDER).dropna(how="all").round(2).reset_index()
            prof.columns = ["Tingkat", "Kecamatan", "Elevasi (m)", "Hujan rata-rata", "Skor risiko", "Total banjir"]
            st.dataframe(prof, width="stretch", hide_index=True)
            show_visual_guide("profil klaster", [
                ("Elevasi", "Rata-rata ketinggian wilayah dalam klaster."),
                ("Skor risiko", "Rata-rata skor risiko majemuk bulanan."),
                ("Total banjir", "Jumlah kejadian banjir seluruh kecamatan dalam klaster."),
            ])

    st.markdown("---")
    st.subheader("Deteksi anomali cuaca dan muka laut (Isolation Forest)")
    an = df[df["is_anomaly"]]
    a1, a2, a3 = st.columns(3)
    a1.metric("Observasi anomali", f"{len(an):,}")
    a2.metric("Persentase dari observasi", f"{len(an) / len(df) * 100:.1f}%")
    a3.metric("% anomali yang banjir", f"{an['banjir'].mean() * 100:.1f}%" if len(an) else "n/a")
    show_visual_guide("anomali", [
        ("Anomali", "Observasi yang nilainya jauh berbeda dari pola umum menurut model Isolation Forest (kontaminasi 5%)."),
        ("Variabel pemicu", "Variabel yang paling menyimpang pada observasi anomali."),
        ("Skor anomali", "Semakin negatif, semakin ganjil observasi tersebut; skor negatif berarti ditandai anomali."),
        ("Catatan", "Anomali tidak selalu berarti banjir; ini penanda untuk diperiksa lebih lanjut."),
    ])
    if an.empty:
        st.info("Tidak ada observasi anomali pada filter yang dipilih.")
    else:
        cl, cr = st.columns(2)
        with cl:
            af = an["anomaly_feature"].value_counts().reset_index()
            af.columns = ["variabel", "jumlah"]
            fig_af = px.bar(
                af.sort_values("jumlah"), x="jumlah", y="variabel", orientation="h",
                labels={"jumlah": "Jumlah anomali", "variabel": "Variabel pemicu"},
                color_discrete_sequence=[ALERT_RED], template="plotly_dark",
            )
            style_fig(fig_af, 340)
            st.plotly_chart(fig_af, width="stretch")
        with cr:
            at = an.groupby("periode", as_index=False).size().rename(columns={"size": "jumlah"})
            fig_at = px.bar(
                at, x="periode", y="jumlah", labels={"periode": "Bulan", "jumlah": "Jumlah anomali"},
                color_discrete_sequence=[WARN_AMBER], template="plotly_dark",
            )
            style_fig(fig_at, 340)
            st.plotly_chart(fig_at, width="stretch")
        st.markdown("**15 observasi paling anomali (skor paling negatif)**")
        top_an = an.sort_values("anomaly_score", ascending=True).head(15)[
            ["periode", "kabupaten_kota", "kecamatan", "anomaly_feature", "anomaly_score",
             "avg_rainfall", "max_rainfall", "sea_level_max", "banjir"]
        ].copy()
        top_an["periode"] = top_an["periode"].dt.strftime("%b %Y")
        top_an.columns = ["Periode", "Kab/Kota", "Kecamatan", "Variabel pemicu", "Skor anomali",
                          "Hujan rata-rata", "Hujan maksimum", "Muka laut maks", "Banjir"]
        st.dataframe(top_an.round(3), width="stretch", hide_index=True)

# ==============================================================================
# TAB 5: PREDIKSI RISIKO
# ==============================================================================
with tab5:
    st.subheader("Prediksi banjir model Two-Stage Random Forest")
    st.caption(
        "Prediksi hanya tersedia untuk data uji pada wilayah dataran rendah (elevasi ≤ 15 m). "
        "Jumlah kejadian banjir pada data uji sangat sedikit, sehingga metrik berikut perlu dibaca hati-hati."
    )
    if df_p.empty:
        st.info("Tidak ada data prediksi untuk filter yang dipilih (prediksi hanya mencakup wilayah pesisir).")
    else:
        tp = int(((df_p["actual_banjir"] == 1) & (df_p["predicted_banjir"] == 1)).sum())
        fp = int(((df_p["actual_banjir"] == 0) & (df_p["predicted_banjir"] == 1)).sum())
        fn = int(((df_p["actual_banjir"] == 1) & (df_p["predicted_banjir"] == 0)).sum())
        tn = int(((df_p["actual_banjir"] == 0) & (df_p["predicted_banjir"] == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (tp + fp) and (tp + fn) and (prec + rec) else float("nan")
        acc = (tp + tn) / len(df_p)

        def pct(x):
            return "n/a" if pd.isna(x) else f"{x * 100:.1f}%"

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Data uji", f"{len(df_p):,}")
        m2.metric("Banjir aktual", f"{tp + fn:,}")
        m3.metric("Recall", pct(rec))
        m4.metric("Precision", pct(prec))
        m5.metric("F1-score", pct(f1))
        show_visual_guide("metrik model", [
            ("Recall", "Dari semua banjir yang benar-benar terjadi, berapa persen yang berhasil ditangkap model."),
            ("Precision", "Dari semua peringatan banjir yang dikeluarkan model, berapa persen yang benar."),
            ("F1-score", "Rata-rata harmonik precision dan recall."),
            ("Ambang keputusan", f"Model memberi peringatan jika probabilitas ≥ {df_p['decision_threshold'].iloc[0]:.2f}."),
            ("Akurasi", f"{acc * 100:.1f}% terlihat tinggi karena hampir semua observasi aman; jangan dijadikan satu-satunya ukuran."),
        ])

        st.markdown("---")
        cl, cr = st.columns(2)
        with cl:
            st.subheader("Matriks kebingungan")
            cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Aktual aman", "Aktual banjir"],
                              columns=["Prediksi aman", "Prediksi banjir"])
            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                               template="plotly_dark")
            style_fig(fig_cm, 340)
            fig_cm.update_coloraxes(showscale=False)
            st.plotly_chart(fig_cm, width="stretch")
            show_visual_guide("matriks kebingungan", [
                ("Kiri atas", "Aman dan diprediksi aman (benar)."),
                ("Kanan bawah", "Banjir dan diprediksi banjir (benar)."),
                ("Kanan atas", "Alarm palsu: diprediksi banjir padahal aman."),
                ("Kiri bawah", "Banjir terlewat: diprediksi aman padahal banjir. Ini kesalahan yang paling berbahaya untuk peringatan dini."),
            ])
        with cr:
            st.subheader("Distribusi probabilitas risiko")
            dd = df_p.copy()
            dd["aktual"] = np.where(dd["actual_banjir"] == 1, "Banjir", "Aman")
            fig_h = px.strip(
                dd, x="risk_probability", y="aktual", color="aktual", orientation="h",
                stripmode="overlay", category_orders={"aktual": ["Aman", "Banjir"]},
                hover_name="kecamatan",
                hover_data={
                    "kabupaten_kota": True,
                    "year": True,
                    "month_name": True,
                    "risk_probability": ":.3f",
                    "aktual": True,
                },
                color_discrete_map={"Aman": NEUTRAL_GRAY, "Banjir": ALERT_RED},
                labels={"risk_probability": "Probabilitas banjir", "aktual": "Kondisi aktual"},
                template="plotly_dark",
            )
            threshold = float(dd["decision_threshold"].iloc[0])
            fig_h.update_traces(jitter=0.55, pointpos=0, marker=dict(size=7), opacity=0.65)
            fig_h.add_vline(
                x=threshold, line_dash="dash", line_color=PRIMARY_BLUE, line_width=2,
                annotation_text=f"Ambang {threshold:.0%}", annotation_position="top",
                annotation_font_color=PRIMARY_BLUE,
            )
            fig_h.update_xaxes(range=[0, 1], tickformat=".0%")
            fig_h.update_yaxes(title=None)
            fig_h.update_layout(showlegend=False)
            style_fig(fig_h, 340)
            st.plotly_chart(fig_h, width="stretch")
            st.caption(
                f"Tiap titik adalah satu observasi data uji; garis putus-putus menandai ambang "
                f"{threshold:.0%}. Titik di sebelah kanan ambang diprediksi banjir."
            )
            show_visual_guide("distribusi probabilitas", [
                ("Sumbu mendatar", "Probabilitas banjir dari 0% sampai 100%."),
                ("Setiap titik", "Satu observasi data uji; posisi vertikal digeser sedikit agar titik yang bertumpuk tetap terlihat."),
                ("Warna", "Kondisi aktual: abu-abu aman dan merah banjir."),
                ("Garis putus-putus", "Ambang keputusan; titik di kanan garis diprediksi banjir."),
                ("Cara membaca", "Titik merah di kiri ambang adalah banjir yang terlewat; titik abu-abu di kanan adalah alarm palsu."),
            ])

        st.markdown("---")
        st.subheader("Observasi dengan probabilitas risiko tertinggi")
        top_p = df_p.sort_values("risk_probability", ascending=False).head(15).copy()
        top_p["periode"] = top_p["month_name"] + " " + top_p["year"].astype(str)
        top_p["aktual"] = np.where(top_p["actual_banjir"] == 1, "Banjir", "Aman")
        top_p = top_p[["periode", "kabupaten_kota", "kecamatan", "risk_probability",
                       "predicted_scenario", "aktual"]]
        top_p.columns = ["Periode", "Kab/Kota", "Kecamatan", "Probabilitas", "Skenario prediksi", "Kondisi aktual"]
        st.dataframe(top_p.round(3), width="stretch", hide_index=True)
        show_visual_guide("tabel risiko tertinggi", [
            ("Probabilitas", "Peluang banjir menurut model."),
            ("Skenario prediksi", "Jenis pemicu yang diperkirakan model."),
            ("Kondisi aktual", "Catatan kejadian sebenarnya, untuk membandingkan prediksi dengan kenyataan."),
        ])


# ==============================================================================
# TAB 6: PERINGATAN DINI
# ==============================================================================
with tab6:
    st.subheader("Ringkasan risiko pada data uji")
    if df_p.empty:
        st.info("Tidak ada data prediksi untuk filter yang dipilih.")
    else:
        thr = float(df_p["decision_threshold"].iloc[0])
        siaga_thr = 0.7 * thr
        waspada_thr = 0.4 * thr
        st.info(
            "Ini ringkasan hasil pada data uji historis, bukan peringatan untuk kondisi saat ini "
            "atau prakiraan masa depan."
        )
        st.caption(
            f"Ambang level: Awas ≥ {thr:.0%} · Siaga ≥ {siaga_thr:.1%} · "
            f"Waspada ≥ {waspada_thr:.1%} · Normal < {waspada_thr:.1%}."
        )

        def level(p):
            if p >= thr:
                return "Awas"
            if p >= siaga_thr:
                return "Siaga"
            if p >= waspada_thr:
                return "Waspada"
            return "Normal"

        LEVEL_ORDER = ["Awas", "Siaga", "Waspada", "Normal"]
        LEVEL_COLORS = {"Awas": ALERT_RED, "Siaga": "#E07A3F", "Waspada": WARN_AMBER, "Normal": NEUTRAL_GRAY}
        w = df_p.copy()
        w["level"] = w["risk_probability"].apply(level)
        w["periode"] = w["month_name"] + " " + w["year"].astype(str)

        l_cols = st.columns(4)
        for col, lv in zip(l_cols, LEVEL_ORDER):
            col.metric(lv, f"{int((w['level'] == lv).sum()):,}")

        st.markdown("---")
        st.subheader("10 kecamatan dengan probabilitas tertinggi")
        rk = (
            w.groupby(["kecamatan", "kabupaten_kota"], as_index=False)
            .agg(
                prob_maks=("risk_probability", "max"),
                prob_rata=("risk_probability", "mean"),
                banjir=("actual_banjir", "sum"),
                observasi=("risk_probability", "size"),
            )
            .sort_values("prob_maks", ascending=False)
            .head(10)
        )
        rk["level"] = rk["prob_maks"].apply(level)
        rk["label_prob"] = rk["prob_maks"].map(lambda p: f"{p:.0%}")
        fig_rk = px.bar(
            rk,
            x="prob_maks",
            y="kecamatan",
            text="label_prob",
            orientation="h",
            color="level",
            color_discrete_map=LEVEL_COLORS,
            category_orders={"level": LEVEL_ORDER},
            labels={
                "prob_maks": "Probabilitas maksimum",
                "kecamatan": "Kecamatan",
                "level": "Level risiko",
            },
            hover_data={
                "kabupaten_kota": True,
                "prob_rata": ":.1%",
                "banjir": True,
                "observasi": True,
                "label_prob": False,
            },
            template="plotly_dark",
        )
        fig_rk.update_traces(textposition="outside", textfont_color="#263238", cliponaxis=False)
        fig_rk.add_vline(
            x=thr,
            line_dash="dash",
            line_color=PRIMARY_BLUE,
            line_width=2,
            annotation_text=f"Ambang Awas {thr:.0%}",
            annotation_position="top",
            annotation_font_color=PRIMARY_BLUE,
        )
        fig_rk.update_xaxes(range=[0, 1.12], tickformat=".0%")
        fig_rk.update_yaxes(autorange="reversed")
        style_fig(fig_rk, 460)
        fig_rk.update_layout(
            legend=dict(
                title="Level risiko",
                orientation="h",
                x=0.5,
                xanchor="center",
                y=1.2,
                yanchor="bottom",
            ),
            margin=dict(l=10, r=10, t=85, b=55),
        )
        st.plotly_chart(fig_rk, width="stretch")
        st.caption(
            "Batang menunjukkan probabilitas tertinggi yang tercatat untuk tiap kecamatan pada data uji "
            "sesuai filter. Arahkan kursor untuk melihat rata-rata probabilitas, jumlah observasi, "
            "dan banjir aktual."
        )

        st.markdown("---")
        st.subheader("Detail observasi berstatus Waspada ke atas")
        alerts = w[w["level"] != "Normal"].sort_values("risk_probability", ascending=False)
        if alerts.empty:
            st.info("Tidak ada observasi berstatus Waspada atau lebih pada filter yang dipilih.")
        else:
            alert_table = alerts[
                [
                    "periode",
                    "kabupaten_kota",
                    "kecamatan",
                    "risk_probability",
                    "level",
                    "actual_banjir",
                ]
            ].copy()
            alert_table["risk_probability"] = alert_table["risk_probability"].map(
                lambda p: f"{p:.1%}"
            )
            alert_table["actual_banjir"] = alert_table["actual_banjir"].map(
                {1: "Banjir", 0: "Tidak banjir"}
            )
            alert_table.columns = [
                "Periode",
                "Kabupaten / Kota",
                "Kecamatan",
                "Probabilitas",
                "Level",
                "Kondisi aktual",
            ]
            st.dataframe(alert_table, width="stretch", hide_index=True)
        show_visual_guide("peringatan dini", [
            ("Level", "Awas, Siaga, Waspada, dan Normal ditentukan dari ambang probabilitas yang ditampilkan."),
            ("Peringkat", "Probabilitas maksimum per kecamatan; garis vertikal menunjukkan ambang Awas."),
            ("Detail observasi", "Tanggal, wilayah, level, probabilitas model, dan kondisi banjir aktual."),
            ("Catatan", "Seluruh isi tab ini merangkum data uji historis dan bukan prakiraan operasional."),
        ])
