import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pembelian Pengunjung", layout="centered")


@st.cache_resource
def muat():
    model = joblib.load("model.pkl")
    with open("info_fitur.json", encoding="utf-8") as f:
        info = json.load(f)
    return model, info


model, info = muat()

LABEL = {
    "Administrative": "Jumlah halaman administrasi",
    "Administrative_Duration": "Durasi di halaman administrasi (detik)",
    "Informational": "Jumlah halaman informasi",
    "Informational_Duration": "Durasi di halaman informasi (detik)",
    "ProductRelated": "Jumlah halaman produk",
    "ProductRelated_Duration": "Durasi di halaman produk (detik)",
    "BounceRates": "Bounce rate (0 - 0.2)",
    "ExitRates": "Exit rate (0 - 0.2)",
    "PageValues": "Page value (nilai halaman)",
    "SpecialDay": "Kedekatan hari spesial (0 - 1)",
    "Month": "Bulan",
    "OperatingSystems": "Kode sistem operasi",
    "Browser": "Kode browser",
    "Region": "Kode wilayah",
    "TrafficType": "Kode sumber trafik",
    "VisitorType": "Jenis pengunjung",
    "Weekend": "Akhir pekan",
}

# Dua skenario contoh untuk demo (nilai buatan, bukan baris dari dataset)
DASAR = {
    "Administrative": 1, "Administrative_Duration": 9, "Informational": 0,
    "Informational_Duration": 0, "ProductRelated": 18, "ProductRelated_Duration": 600,
    "BounceRates": 0.003, "ExitRates": 0.025, "PageValues": 0, "SpecialDay": 0,
    "Month": "May", "OperatingSystems": "2", "Browser": "2", "Region": "1",
    "TrafficType": "2", "VisitorType": "Returning_Visitor", "Weekend": "False",
}
CONTOH_BELI = {**DASAR, "ProductRelated": 40, "ProductRelated_Duration": 1600,
               "ExitRates": 0.015, "PageValues": 30, "Month": "Nov"}
CONTOH_TIDAK = {**DASAR, "ProductRelated": 3, "ProductRelated_Duration": 60,
                "BounceRates": 0.1, "ExitRates": 0.15}


def isi(contoh):
    for nama, nilai in contoh.items():
        st.session_state[nama] = float(nilai) if nama in info["kolom_angka"] else nilai


if "PageValues" not in st.session_state:
    isi(DASAR)

st.title("Prediksi Pembelian Pengunjung Toko Online")
st.write("Menebak apakah satu sesi kunjungan akan berakhir dengan pembelian "
         "(model Random Forest).")

k1, k2 = st.columns(2)
k1.button("Isi contoh: cenderung beli", on_click=isi, args=(CONTOH_BELI,))
k2.button("Isi contoh: cenderung tidak beli", on_click=isi, args=(CONTOH_TIDAK,))
st.divider()

nilai = {}
kolom_ui = st.columns(2)
for i, nama in enumerate(info["urutan_kolom"]):
    wadah = kolom_ui[i % 2]
    if nama in info["kolom_angka"]:
        a = info["kolom_angka"][nama]
        nilai[nama] = wadah.number_input(
            LABEL[nama], min_value=a["min"], max_value=a["max"], key=nama,
            format="%.3f" if a["max"] <= 1 else "%.1f",
        )
    else:
        pilihan = info["kolom_kategori"][nama]
        if nama in ("OperatingSystems", "Browser", "Region", "TrafficType"):
            pilihan = sorted(pilihan, key=int)
        nilai[nama] = wadah.selectbox(LABEL[nama], pilihan, key=nama)

st.divider()

if st.button("Prediksi", type="primary"):
    data = pd.DataFrame([nilai])[info["urutan_kolom"]]
    hasil = model.predict(data)[0]
    skor = model.predict_proba(data)[0][1]
    if hasil == 1:
        st.success("Cenderung MEMBELI")
    else:
        st.warning("Cenderung TIDAK membeli")
    st.metric("Skor model untuk kelas beli", f"{skor:.0%}")

st.caption("Batas penggunaan: skor bukan probabilitas pasti. Model sangat bergantung "
           "pada Page value dan dilatih dari data satu toko online selama satu tahun, "
           "sehingga belum tentu cocok untuk toko lain.")
