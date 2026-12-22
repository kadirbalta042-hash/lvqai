"""
app.py
======
Öğrenen Vektör Nicemleme (LVQ) — İnteraktif Streamlit Web Uygulaması.

Çalıştırmak için:
    streamlit run app.py
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import streamlit as st

from lvq_algoritma import (
    BasitKNN,
    LVQSiniflandirici,
    MinMaxOlcekleyici,
    metrik_hesapla,
    tabakali_bol,
    tahmin_suresi_olc,
)
from veri_setleri import (
    elma_limon_seti,
    iki_ay_seti,
    iris_veri_seti,
    olceksiz_tuzak_verisi,
    sunum_ornek_verisi,
    uc_sinifli_meyve_seti,
)

# =============================================================================
# SAYFA AYARLARI VE ÖZEL STİL
# =============================================================================

st.set_page_config(
    page_title="LVQ Görsel Laboratuvarı · Öğrenen Vektör Nicemleme",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
      .hero-box {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 60%, #1E3A8A 100%);
        color: #F8FAFC;
        padding: 1.35rem 1.7rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        border-left: 6px solid #3B82F6;
      }
      .hero-box h1 { margin: 0 0 0.3rem 0; font-size: 1.75rem; font-weight: 800; color: #FFFFFF; }
      .hero-box p { margin: 0; color: #CBD5E1; font-size: 0.96rem; }
      .trace-card {
        background: #FFFFFF;
        border: 1.5px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
      }
      .trace-ok { border-left: 5px solid #10B981; background: #F0FDF4; }
      .trace-err { border-left: 5px solid #EF4444; background: #FEF2F2; }
      .trace-win { border-left: 5px solid #7C3AED; background: #F5F3FF; }
      .trace-info { border-left: 5px solid #2563EB; background: #EFF6FF; }
      .formula-pill {
        font-family: 'Consolas', monospace;
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        margin-top: 0.45rem;
        font-size: 0.88rem;
        color: #0F172A;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

RENKLER_NOKTA = ["#EF4444", "#F59E0B", "#2563EB"]
RENKLER_BOLGE = ["#FEE2E2", "#FEF3C7", "#DBEAFE"]
RENKLER_YILDIZ = ["#B91C1C", "#B45309", "#1D4ED8"]


# =============================================================================
# YARDIMCI VERİ VE ÇİZİM FONKSİYONLARI
# =============================================================================

def veri_seti_yukle(ad: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], Tuple[float, float], Tuple[float, float]]:
    if ad == "Elma vs Limon (2 Sınıf)":
        X, y, s, oz = elma_limon_seti(n_ornek=120, tohum=42)
        return X, y, s, oz, (0.0, 10.0), (0.0, 10.0)
    if ad == "3 Sınıflı Meyve Kümesi":
        X, y, s, oz = uc_sinifli_meyve_seti(n_ornek=135, tohum=42)
        return X, y, s, oz, (0.0, 10.0), (0.0, 10.0)
    if ad == "İki Ay · Doğrusal Olmayan":
        X, y, s, oz = iki_ay_seti(n_ornek=180, gurultu=0.15, tohum=7)
        return X, y, s, oz, (float(X[:, 0].min() - 0.5), float(X[:, 0].max() + 0.5)), (float(X[:, 1].min() - 0.5), float(X[:, 1].max() + 0.5))
    # Sunumdaki 2 adımlı el hesabı
    d = sunum_ornek_verisi()
    return d["X_egitim"], d["y_egitim"], d["sinif_isimleri"], d["ozellik_isimleri"], (0.0, 10.0), (0.0, 10.0)


def baslangic_prototip_olustur(
    X: np.ndarray, y: np.ndarray, veri_adi: str, sinif_basi: int, tohum: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    if veri_adi == "Sunumdaki 2 Adımlı El Hesabı":
        d = sunum_ornek_verisi()
        return d["baslangic_prototipleri"].copy(), d["baslangic_etiketleri"].copy()

    rng = np.random.default_rng(tohum + sinif_basi * 11)
    p_list, e_list = [], []
    for sinif in np.unique(y):
        alt = X[y == sinif]
        k = min(sinif_basi, len(alt))
        secilen = rng.choice(len(alt), size=k, replace=False)
        for idx in secilen:
            # Hareketin görsel olarak net izlenebilmesi için hafif sapma ile başlat
            sapma = rng.normal(0.0, 0.35 if veri_adi != "İki Ay · Doğrusal Olmayan" else 0.12, size=2)
            p_list.append(alt[idx] + sapma)
            e_list.append(int(sinif))
    return np.vstack(p_list), np.array(e_list, dtype=int)


def tek_adim_guncelle(
    x: np.ndarray,
    gercek: int,
    prototipler: np.ndarray,
    etiketler: np.ndarray,
    varyant: str,
    alpha: float,
    pencere: float,
    epsilon: float,
    tur: int,
) -> Dict[str, object]:
    """Tek bir eğitim örneği için LVQ1 / LVQ2.1 / LVQ3 güncellemesi yapar ve ayrıntılı iz döner."""
    mesafeler = LVQSiniflandirici.oklid_mesafeleri(x, prototipler)
    sirali = np.argsort(mesafeler)
    c1 = int(sirali[0])
    c1_etk = int(etiketler[c1])
    dogru_mu = c1_etk == gercek
    eski1 = prototipler[c1].copy()

    hareketler = []
    if varyant == "LVQ1" or len(prototipler) < 2:
        isaret = 1.0 if dogru_mu else -1.0
        prototipler[c1] = prototipler[c1] + isaret * alpha * (x - prototipler[c1])
        hareketler.append((c1, eski1, prototipler[c1].copy(), "#059669" if dogru_mu else "#DC2626"))
        durum_tipi = "ok" if dogru_mu else "err"
        baslik = "✓ DOĞRU TAHMİN → ÇEK (+α)" if dogru_mu else "✗ YANLIŞ TAHMİN → İT (−α)"
        fark = x - eski1
        formul = (
            f"W{c1+1}(yeni) = ({eski1[0]:.2f}, {eski1[1]:.2f}) "
            f"{'+' if dogru_mu else '−'} {alpha:.2f} · ({fark[0]:.2f}, {fark[1]:.2f}) "
            f"= ({prototipler[c1, 0]:.2f}, {prototipler[c1, 1]:.2f})"
        )
    else:
        c2 = int(sirali[1])
        c2_etk = int(etiketler[c2])
        d1, d2 = float(mesafeler[c1]), float(mesafeler[c2])
        s_esik = (1.0 - pencere) / (1.0 + pencere)
        oran = min(d1 / d2, d2 / d1) if (d1 > 0 and d2 > 0) else 0.0
        pencere_ici = oran > s_esik

        if pencere_ici and (c1_etk != c2_etk) and (c1_etk == gercek or c2_etk == gercek):
            eski2 = prototipler[c2].copy()
            ince_a = alpha * 0.65
            if c1_etk == gercek:
                prototipler[c1] += ince_a * (x - prototipler[c1])
                prototipler[c2] -= ince_a * (x - prototipler[c2])
                hareketler.append((c1, eski1, prototipler[c1].copy(), "#059669"))
                hareketler.append((c2, eski2, prototipler[c2].copy(), "#DC2626"))
            else:
                prototipler[c1] -= ince_a * (x - prototipler[c1])
                prototipler[c2] += ince_a * (x - prototipler[c2])
                hareketler.append((c1, eski1, prototipler[c1].copy(), "#DC2626"))
                hareketler.append((c2, eski2, prototipler[c2].copy(), "#059669"))
            durum_tipi = "win"
            baslik = f"⚡ {varyant} PENCERE ÇİFT GÜNCELLEME!"
            formul = (
                f"Oran d₁/d₂ = {oran:.2f} > s({s_esik:.2f}) → İki rakip aynı anda güncellendi!\n"
                f"W{c1+1} → ({prototipler[c1,0]:.2f}, {prototipler[c1,1]:.2f})  |  "
                f"W{c2+1} → ({prototipler[c2,0]:.2f}, {prototipler[c2,1]:.2f})"
            )
        elif varyant == "LVQ3" and pencere_ici and (c1_etk == gercek and c2_etk == gercek):
            eski2 = prototipler[c2].copy()
            adim_a = epsilon * alpha
            prototipler[c1] += adim_a * (x - prototipler[c1])
            prototipler[c2] += adim_a * (x - prototipler[c2])
            hareketler.append((c1, eski1, prototipler[c1].copy(), "#059669"))
            hareketler.append((c2, eski2, prototipler[c2].copy(), "#059669"))
            durum_tipi = "ok"
            baslik = "⚖️ LVQ3 DENGE GÜNCELLEMESİ (+ε·α)"
            formul = (
                f"Her iki yakın prototip de doğru sınıfta (ε·α = {adim_a:.3f}).\n"
                f"W{c1+1} ve W{c2+1} nazikçe yaklaştırıldı (drift önlendi)."
            )
        elif tur < 2:
            isaret = 1.0 if dogru_mu else -1.0
            prototipler[c1] += isaret * alpha * (x - prototipler[c1])
            hareketler.append((c1, eski1, prototipler[c1].copy(), "#059669" if dogru_mu else "#DC2626"))
            durum_tipi = "ok" if dogru_mu else "err"
            baslik = "✓ Isınma (LVQ1) → ÇEK (+α)" if dogru_mu else "✗ Isınma (LVQ1) → İT (−α)"
            formul = f"Yeni W{c1+1} = ({prototipler[c1,0]:.2f}, {prototipler[c1,1]:.2f})"
        else:
            durum_tipi = "info"
            baslik = "⏭ Pencere Dışında (Güncelleme Atlandı)"
            formul = f"Oran d₁/d₂ = {oran:.2f} ≤ s({s_esik:.2f}) — Sınırdan uzak güvenli veri."

    return {
        "x": x.copy(),
        "gercek": gercek,
        "sirali": sirali,
        "mesafeler": mesafeler,
        "hareketler": hareketler,
        "durum_tipi": durum_tipi,
        "baslik": baslik,
        "formul": formul,
        "alpha": alpha,
    }


def voronoi_grafik_ciz(
    X: np.ndarray,
    y: np.ndarray,
    prototipler: np.ndarray,
    etiketler: np.ndarray,
    sinif_isimleri: List[str],
    ozellik_isimleri: List[str],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    varyant: str,
    pencere: float,
    izler: Optional[List[np.ndarray]] = None,
    son_iz: Optional[Dict[str, object]] = None,
    test_noktasi: Optional[np.ndarray] = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.6, 5.5), dpi=160)

    # 1) Voronoi bölgeleri ve LVQ2.1/LVQ3 pencere bandı
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 220), np.linspace(ylim[0], ylim[1], 220))
    izgara = np.c_[xx.ravel(), yy.ravel()]
    fark = izgara[:, np.newaxis, :] - prototipler[np.newaxis, :, :]
    mesafe = np.sqrt(np.sum(fark ** 2, axis=2))
    sirali = np.argsort(mesafe, axis=1)
    en_yakin_sinif = etiketler[sirali[:, 0]].reshape(xx.shape)

    n_sinif = len(sinif_isimleri)
    cmap = ListedColormap(RENKLER_BOLGE[:n_sinif])
    ax.contourf(xx, yy, en_yakin_sinif, levels=np.arange(-0.5, n_sinif + 0.5, 1), cmap=cmap, alpha=0.68, zorder=0)
    ax.contour(xx, yy, en_yakin_sinif, levels=np.arange(0.5, n_sinif, 1), colors="#4F46E5", linewidths=2.0, linestyles="--", zorder=2)

    if varyant != "LVQ1" and len(prototipler) >= 2:
        d1 = mesafe[np.arange(len(izgara)), sirali[:, 0]]
        d2 = mesafe[np.arange(len(izgara)), sirali[:, 1]]
        c1 = etiketler[sirali[:, 0]]
        c2 = etiketler[sirali[:, 1]]
        s_esik = (1.0 - pencere) / (1.0 + pencere)
        pencere_maske = ((c1 != c2) & (d2 > 0) & ((d1 / np.maximum(d2, 1e-9)) > s_esik)).reshape(xx.shape)
        ax.contourf(xx, yy, pencere_maske.astype(float), levels=[0.5, 1.5], colors=["#7C3AED"], alpha=0.18, zorder=1)

    # 2) Eğitim noktaları
    for s in range(n_sinif):
        m = y == s
        ax.scatter(
            X[m, 0], X[m, 1], s=44, c=RENKLER_NOKTA[s], edgecolors="#FFFFFF",
            linewidths=0.9, alpha=0.9, zorder=3, label=sinif_isimleri[s]
        )

    # 3) Prototip yürüyüş izleri
    if izler is not None and len(izler) > 1:
        dizi = np.array(izler)
        for j in range(dizi.shape[1]):
            ax.plot(dizi[:, j, 0], dizi[:, j, 1], color="#0F172A", lw=1.6, alpha=0.5, zorder=4)
            ax.scatter(dizi[0, j, 0], dizi[0, j, 1], s=28, c="#FFFFFF", edgecolors="#0F172A", lw=1.1, zorder=4)

    # 4) Son adım vurgusu (mesafe çizgileri + çek/it okları)
    if son_iz is not None:
        xp = son_iz["x"]
        ax.scatter(xp[0], xp[1], s=190, facecolors="none", edgecolors="#0F172A", linewidths=2.4, zorder=6)
        for rank, idx in enumerate(son_iz["sirali"][:2]):
            p_pos = prototipler[idx]
            ax.plot([xp[0], p_pos[0]], [xp[1], p_pos[1]], linestyle="--", color="#0F172A" if rank == 0 else "#94A3B8", lw=1.6 if rank == 0 else 1.1, zorder=5)
        for _, eski, yeni, renk in son_iz["hareketler"]:
            ax.scatter(eski[0], eski[1], marker="*", s=220, c="#94A3B8", edgecolors="#475569", alpha=0.55, zorder=5)
            if np.linalg.norm(yeni - eski) > 1e-4:
                ax.annotate(
                    "", xy=(yeni[0], yeni[1]), xytext=(eski[0], eski[1]),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.5", color=renk, lw=2.8), zorder=7
                )

    # 5) Prototip yıldızları
    for j, (px, py) in enumerate(prototipler):
        etk = int(etiketler[j])
        ax.scatter(px, py, marker="*", s=380, c=RENKLER_YILDIZ[etk], edgecolors="#FFFFFF", linewidths=1.5, zorder=8)
        ax.annotate(
            f"W{j+1}", (px, py), xytext=(0, 12), textcoords="offset points",
            ha="center", fontsize=9.5, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.9), zorder=9
        )

    # 6) Canlı test noktası (isteğe bağlı)
    if test_noktasi is not None:
        d_test = LVQSiniflandirici.oklid_mesafeleri(test_noktasi, prototipler)
        kazanan = int(np.argmin(d_test))
        ax.plot([test_noktasi[0], prototipler[kazanan, 0]], [test_noktasi[1], prototipler[kazanan, 1]], color="#2563EB", lw=2.2, linestyle=":", zorder=7)
        ax.scatter(test_noktasi[0], test_noktasi[1], marker="D", s=140, c="#0F172A", edgecolors="#FFFFFF", lw=2, zorder=9, label="Test Noktası")

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(ozellik_isimleri[0], fontsize=10, fontweight="bold", color="#334155")
    ax.set_ylabel(ozellik_isimleri[1], fontsize=10, fontweight="bold", color="#334155")
    ax.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92)
    fig.tight_layout()
    return fig


# =============================================================================
# ÜST BANNER VE YAN MENÜ
# =============================================================================

st.markdown(
    """
    <div class="hero-box">
      <h1>🧠 Öğrenen Vektör Nicemleme (LVQ) — İnteraktif Görsel Laboratuvar</h1>
      <p>Sıfırdan NumPy ile geliştirilmiş <strong>LVQ1 · LVQ2.1 · LVQ3</strong> uygulaması — prototiplerin nasıl çekilip itildiğini, Voronoi karar sınırlarının nasıl oluştuğunu ve gerçek Iris verisindeki performansını canlı keşfet!</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Simülatör Ayarları")
    veri_adi = st.selectbox(
        "Veri Seti",
        [
            "Elma vs Limon (2 Sınıf)",
            "3 Sınıflı Meyve Kümesi",
            "İki Ay · Doğrusal Olmayan",
            "Sunumdaki 2 Adımlı El Hesabı",
        ],
    )
    varyant = st.radio("LVQ Varyantı", ["LVQ1", "LVQ2.1", "LVQ3"], horizontal=True)

    if veri_adi == "Sunumdaki 2 Adımlı El Hesabı":
        sinif_basi = 1
        alpha_baslangic = 0.20
        pencere_w = 0.30
        alpha_azalt = False
        st.info("Sunumdaki el hesabı sabit değerlerle çalışır: W₁(6,6), W₂(2,4), α=0.20")
    else:
        varsayilan_p = 4 if veri_adi == "İki Ay · Doğrusal Olmayan" else 2
        sinif_basi = st.slider("Sınıf Başına Prototip", 1, 5, varsayilan_p)
        alpha_baslangic = st.slider("Başlangıç Öğrenme Oranı (α)", 0.05, 0.50, 0.20, 0.05)
        pencere_w = st.slider("Pencere Genişliği (w)", 0.10, 0.50, 0.30, 0.05) if varyant != "LVQ1" else 0.30
        alpha_azalt = st.checkbox("Tur ilerledikçe α'yı azalt (Decay)", value=True)

    toplam_tur = st.slider("Tam Eğitim Tur Sayısı (Epoch)", 5, 40, 20, 5)
    iz_goster = st.checkbox("Prototip yürüyüş izlerini göster", value=True)

    st.divider()
    st.caption("📘 Saf NumPy ile sıfırdan uygulanmıştır · Hiçbir hazır LVQ kütüphanesi içermez.")


# =============================================================================
# SESSION STATE YÖNETİMİ (TAB 1 SİMÜLATÖRÜ)
# =============================================================================

ayar_anahtari = (veri_adi, varyant, sinif_basi, alpha_baslangic, pencere_w, alpha_azalt)


def sim_sifirla() -> None:
    X, y, sinif_adlari, ozellik_adlari, xlim, ylim = veri_seti_yukle(veri_adi)
    prototipler, etiketler = baslangic_prototip_olustur(X, y, veri_adi, sinif_basi)
    st.session_state.ayar_anahtari = ayar_anahtari
    st.session_state.X = X
    st.session_state.y = y
    st.session_state.sinif_adlari = sinif_adlari
    st.session_state.ozellik_adlari = ozellik_adlari
    st.session_state.xlim = xlim
    st.session_state.ylim = ylim
    st.session_state.prototipler = prototipler
    st.session_state.etiketler = etiketler
    st.session_state.imlec = 0
    st.session_state.tur = 0
    st.session_state.adim = 0
    st.session_state.son_iz = None
    st.session_state.izler = [prototipler.copy()]

    # Başlangıç doğruluğu ve nicemleme hatası
    m = LVQSiniflandirici()
    m.prototipler_, m.prototip_etiketleri_ = prototipler, etiketler
    st.session_state.dogruluk_gecmisi = [m.dogruluk(X, y) * 100.0]
    st.session_state.hata_gecmisi = [m.nicemleme_hatasi(X)]


if "ayar_anahtari" not in st.session_state or st.session_state.ayar_anahtari != ayar_anahtari:
    sim_sifirla()


def guncel_alpha_hesapla() -> float:
    if not alpha_azalt:
        return alpha_baslangic
    return float(max(alpha_baslangic * 0.08, alpha_baslangic * (1.0 - st.session_state.tur / max(toplam_tur, 1))))


def metrik_kaydet() -> None:
    m = LVQSiniflandirici()
    m.prototipler_, m.prototip_etiketleri_ = st.session_state.prototipler, st.session_state.etiketler
    st.session_state.dogruluk_gecmisi.append(m.dogruluk(st.session_state.X, st.session_state.y) * 100.0)
    st.session_state.hata_gecmisi.append(m.nicemleme_hatasi(st.session_state.X))


# =============================================================================
# 4 ANA SEKME
# =============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🎮 Adım Adım LVQ Simülatörü",
    "⚖️ LVQ1 vs LVQ2.1 vs LVQ3",
    "🌸 Gerçek Veri: Fisher Iris & k-NN",
    "📚 Sıfırdan LVQ Mantığı",
])

# -----------------------------------------------------------------------------
# TAB 1: ADIM ADIM İNTERAKTİF SİMÜLATÖR
# -----------------------------------------------------------------------------
with tab1:
    c_btn1, c_btn2, c_btn3, c_btn4 = st.columns(4)
    if c_btn1.button("⏭ 1 Örnek İlerle", width="stretch", type="primary"):
        idx = st.session_state.imlec
        a = guncel_alpha_hesapla()
        iz = tek_adim_guncelle(
            st.session_state.X[idx],
            int(st.session_state.y[idx]),
            st.session_state.prototipler,
            st.session_state.etiketler,
            varyant,
            a,
            pencere_w,
            0.15,
            st.session_state.tur,
        )
        st.session_state.son_iz = iz
        st.session_state.adim += 1
        st.session_state.imlec += 1
        st.session_state.izler.append(st.session_state.prototipler.copy())
        if st.session_state.imlec >= len(st.session_state.X):
            st.session_state.imlec = 0
            st.session_state.tur += 1
        metrik_kaydet()

    if c_btn2.button("⏩ 1 Tur (Epoch) Eğit", width="stretch"):
        a = guncel_alpha_hesapla()
        for i in range(len(st.session_state.X)):
            iz = tek_adim_guncelle(
                st.session_state.X[i],
                int(st.session_state.y[i]),
                st.session_state.prototipler,
                st.session_state.etiketler,
                varyant,
                a,
                pencere_w,
                0.15,
                st.session_state.tur,
            )
            st.session_state.son_iz = iz
            st.session_state.adim += 1
        st.session_state.imlec = 0
        st.session_state.tur += 1
        st.session_state.izler.append(st.session_state.prototipler.copy())
        metrik_kaydet()

    if c_btn3.button(f"🚀 Tamamını Eğit ({toplam_tur} Tur)", width="stretch"):
        for _ in range(toplam_tur):
            a = guncel_alpha_hesapla()
            for i in range(len(st.session_state.X)):
                iz = tek_adim_guncelle(
                    st.session_state.X[i],
                    int(st.session_state.y[i]),
                    st.session_state.prototipler,
                    st.session_state.etiketler,
                    varyant,
                    a,
                    pencere_w,
                    0.15,
                    st.session_state.tur,
                )
                st.session_state.son_iz = iz
                st.session_state.adim += 1
            st.session_state.tur += 1
            st.session_state.izler.append(st.session_state.prototipler.copy())
            metrik_kaydet()
        st.session_state.imlec = 0

    if c_btn4.button("↺ Sıfırla", width="stretch"):
        sim_sifirla()
        st.rerun()

    # Güncel metrikler
    gecici_model = LVQSiniflandirici()
    gecici_model.prototipler_ = st.session_state.prototipler
    gecici_model.prototip_etiketleri_ = st.session_state.etiketler
    y_tah = gecici_model.tahmin_et(st.session_state.X)
    met = metrik_hesapla(st.session_state.y, y_tah)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Doğruluk", f"%{met['dogruluk'] * 100:.1f}")
    k2.metric("Makro F1", f"{met['makro_f1']:.3f}")
    k3.metric("Tur / İşlenen Örnek", f"{st.session_state.tur} / {st.session_state.adim}")
    k4.metric("Güncel α", f"{guncel_alpha_hesapla():.3f}")

    col_plot, col_info = st.columns([1.45, 1.0], gap="medium")

    with col_info:
        st.subheader("🧮 Canlı Adım Hesabı (Şeffaf Beyin)")
        if st.session_state.son_iz is None:
            st.markdown(
                """
                <div class="trace-card trace-info">
                  <strong>HAZIR!</strong><br>
                  Yukarıdan <strong>⏭ 1 Örnek İlerle</strong> butonuna basarak tek bir verinin Öklid mesafelerini, kazanan prototipi ve <code>+α ÇEK / −α İT</code> formülünü canlı görebilirsin.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            iz = st.session_state.son_iz
            sinif_ad = st.session_state.sinif_adlari
            s_idx = iz["sirali"]
            m_d = iz["mesafeler"]
            en_yakin_metin = " &nbsp;|&nbsp; ".join(
                f"{'★ ' if r == 0 else ''}d(x, W{i+1}[{sinif_ad[int(st.session_state.etiketler[i])]}]) = <b>{m_d[i]:.2f}</b>"
                for r, i in enumerate(s_idx[:2])
            )
            st.markdown(
                f"""
                <div class="trace-card trace-{iz['durum_tipi']}">
                  <div style="font-weight:800; margin-bottom:4px;">{iz['baslik']}</div>
                  <div style="font-size:0.9rem;">
                    Veri: <code>({iz['x'][0]:.2f}, {iz['x'][1]:.2f})</code> · Gerçek Sınıf: <strong>{sinif_ad[iz['gercek']]}</strong><br>
                    {en_yakin_metin}
                  </div>
                  <div class="formula-pill">{iz['formul'].replace(chr(10), '<br>')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("🧪 Canlı Test Noktası (Ağırlıklar Sabit)")
        test_aktif = st.checkbox("Grafikte test noktası göster ve tahmin et", value=(veri_adi == "Sunumdaki 2 Adımlı El Hesabı"))
        test_pt = None
        if test_aktif:
            xlim, ylim = st.session_state.xlim, st.session_state.ylim
            t_col1, t_col2 = st.columns(2)
            varsayilan_tx = 3.0 if veri_adi == "Sunumdaki 2 Adımlı El Hesabı" else round((xlim[0] + xlim[1]) / 2, 1)
            varsayilan_ty = 4.5 if veri_adi == "Sunumdaki 2 Adımlı El Hesabı" else round((ylim[0] + ylim[1]) / 2, 1)
            tx = t_col1.slider("Test x₁", float(xlim[0]), float(xlim[1]), float(varsayilan_tx), 0.1)
            ty = t_col2.slider("Test x₂", float(ylim[0]), float(ylim[1]), float(varsayilan_ty), 0.1)
            test_pt = np.array([tx, ty])
            d_t = LVQSiniflandirici.oklid_mesafeleri(test_pt, st.session_state.prototipler)
            w_best = int(np.argmin(d_t))
            tahmin_ad = st.session_state.sinif_adlari[int(st.session_state.etiketler[w_best])]
            st.success(f"💎 En yakın prototip: **W{w_best + 1}** (d = `{d_t[w_best]:.2f}`) → Tahmin: **{tahmin_ad}**")

        st.subheader("🧩 Karışıklık Matrisi")
        cm_df = pd.DataFrame(
            met["karisiklik_matrisi"],
            index=[f"Gerçek: {s}" for s in st.session_state.sinif_adlari],
            columns=[f"Tahmin: {s}" for s in st.session_state.sinif_adlari],
        )
        st.dataframe(cm_df, width="stretch")

    with col_plot:
        fig_vor = voronoi_grafik_ciz(
            st.session_state.X,
            st.session_state.y,
            st.session_state.prototipler,
            st.session_state.etiketler,
            st.session_state.sinif_adlari,
            st.session_state.ozellik_adlari,
            st.session_state.xlim,
            st.session_state.ylim,
            varyant,
            pencere_w,
            izler=st.session_state.izler if iz_goster else None,
            son_iz=st.session_state.son_iz,
            test_noktasi=test_pt,
        )
        st.pyplot(fig_vor, width="stretch")
        plt.close(fig_vor)

    # Alt satır: Öğrenme eğrisi
    if len(st.session_state.dogruluk_gecmisi) > 1:
        st.subheader("📈 Eğitim Doğruluğu ve Nicemleme Hatası Evrimi")
        g1, g2 = st.columns(2)
        g1.line_chart(pd.DataFrame({"Doğruluk (%)": st.session_state.dogruluk_gecmisi}), height=210)
        g2.line_chart(pd.DataFrame({"Ortalama Nicemleme Hatası": st.session_state.hata_gecmisi}), height=210)


# -----------------------------------------------------------------------------
# TAB 2: LVQ1 vs LVQ2.1 vs LVQ3 KARŞILAŞTIRMA
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("⚖️ LVQ1, LVQ2.1 ve LVQ3 — Aynı Veri Bölünmesinde Yan Yana Kıyaslama")
    st.write(
        "Üç algoritma **aynı tabakalı eğitim/test bölünmesi** ve **aynı başlangıç parametreleriyle** eğitilerek "
        "karar sınırları ve test metrikleri karşılaştırılır."
    )
    k_c1, k_c2, k_c3 = st.columns(3)
    k_veri = k_c1.selectbox("Karşılaştırma Veri Seti", ["Elma vs Limon (2 Sınıf)", "İki Ay · Doğrusal Olmayan", "3 Sınıflı Meyve Kümesi"])
    k_proto = k_c2.slider("Sınıf Başına Prototip (Kıyas)", 1, 5, 3 if k_veri == "İki Ay · Doğrusal Olmayan" else 2)
    k_tur = k_c3.slider("Eğitim Turu (Kıyas)", 10, 50, 35, 5)

    Xk, yk, s_k, oz_k, xl_k, yl_k = veri_seti_yukle(k_veri)
    Xk_eg, Xk_te, yk_eg, yk_te = tabakali_bol(Xk, yk, test_orani=0.30, tohum=42)

    modeller_k = {}
    tablo_satir = []
    for v_ad in ("LVQ1", "LVQ2.1", "LVQ3"):
        m = LVQSiniflandirici(
            sinif_basi_prototip=k_proto,
            ogrenme_orani=0.14,
            tur_sayisi=k_tur,
            varyant=v_ad,
            pencere=0.30,
            epsilon=0.15,
            rastgele_tohum=42,
        ).egit(Xk_eg, yk_eg)
        met_k = metrik_hesapla(yk_te, m.tahmin_et(Xk_te))
        modeller_k[v_ad] = m
        tablo_satir.append({
            "Algoritma": v_ad,
            "Eğitim Doğruluğu": f"%{m.dogruluk(Xk_eg, yk_eg)*100:.1f}",
            "Test Doğruluğu": f"%{met_k['dogruluk']*100:.1f}",
            "Makro F1": round(met_k["makro_f1"], 3),
            "Toplam Prototip": len(m.prototipler_),
        })

    st.dataframe(pd.DataFrame(tablo_satir), width="stretch", hide_index=True)

    cols_v = st.columns(3)
    for col, (v_ad, m) in zip(cols_v, modeller_k.items()):
        with col:
            st.markdown(f"**{v_ad}**")
            fig_m = voronoi_grafik_ciz(
                Xk_te, yk_te, m.prototipler_, m.prototip_etiketleri_,
                s_k, oz_k, xl_k, yl_k, v_ad, 0.30
            )
            st.pyplot(fig_m, width="stretch")
            plt.close(fig_m)


# -----------------------------------------------------------------------------
# TAB 3: GERÇEK VERİ — FISHER IRIS (NORMALİZASYON & k-NN)
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("🌸 Gerçek Dünya Deneyi: Fisher Iris (150 Çiçek · 3 Sınıf · 4 Özellik)")
    st.write(
        "Bu deney iki kritik pratik gerçeği canlı olarak gösterir: "
        "**(1) Özellik ölçeklendirme (Min-Max Normalizasyon) neden şarttır?** ve "
        "**(2) LVQ, k-NN'ye kıyasla nasıl çok daha az bellekle çok daha hızlı çalışır?**"
    )

    ic1, ic2, ic3 = st.columns(3)
    iris_proto = ic1.slider("Iris · Sınıf Başına Prototip", 1, 5, 3)
    iris_tur = ic2.slider("Iris · Eğitim Turu", 15, 70, 50, 5)
    knn_k = ic3.slider("k-NN Komşu Sayısı (k)", 1, 9, 3, 2)

    X_iris, y_iris, iris_sinif, iris_oz = iris_veri_seti()
    X_bozuk = olceksiz_tuzak_verisi(X_iris)
    # KRİTİK ML KURALI: Ölçeklemeden ÖNCE böl -> veri sızıntısı (data leakage) yok!
    X_eg_ham, X_te_ham, y_eg_i, y_te_i = tabakali_bol(X_bozuk, y_iris, test_orani=0.25, tohum=42)

    lvq_ham = LVQSiniflandirici(sinif_basi_prototip=iris_proto, ogrenme_orani=0.15, tur_sayisi=iris_tur, varyant="LVQ3", rastgele_tohum=42).egit(X_eg_ham, y_eg_i)
    met_ham = metrik_hesapla(y_te_i, lvq_ham.tahmin_et(X_te_ham))

    olcek = MinMaxOlcekleyici()
    X_eg_i = olcek.fit_transform(X_eg_ham)
    X_te_i = olcek.transform(X_te_ham)

    lvq_norm = LVQSiniflandirici(sinif_basi_prototip=iris_proto, ogrenme_orani=0.15, tur_sayisi=iris_tur, varyant="LVQ3", rastgele_tohum=42).egit(X_eg_i, y_eg_i)
    met_norm = metrik_hesapla(y_te_i, lvq_norm.tahmin_et(X_te_i))

    knn_model = BasitKNN(k=knn_k).egit(X_eg_i, y_eg_i)
    met_knn = metrik_hesapla(y_te_i, knn_model.tahmin_et(X_te_i))

    lvq_ms = tahmin_suresi_olc(lvq_norm, X_te_i, tekrar=250)
    knn_ms = tahmin_suresi_olc(knn_model, X_te_i, tekrar=250)

    im1, im2, im3, im4 = st.columns(4)
    im1.metric("Ölçeklemesiz LVQ3", f"%{met_ham['dogruluk']*100:.1f}", delta="Bozuk birim (µm vs cm)", delta_color="inverse")
    im2.metric("Normalize LVQ3", f"%{met_norm['dogruluk']*100:.1f}", delta=f"+{(met_norm['dogruluk']-met_ham['dogruluk'])*100:.1f} puan")
    im3.metric("LVQ Bellek Kullanımı", f"{len(lvq_norm.prototipler_)} prototip", delta=f"k-NN: {len(X_eg_i)} ham veri", delta_color="off")
    im4.metric("Tahmin Hızı Avantajı", f"{knn_ms / max(lvq_ms, 1e-9):.1f}x hızlı", delta=f"{lvq_ms:.3f} ms vs {knn_ms:.3f} ms")

    col_i1, col_i2 = st.columns([1.15, 1.0])
    with col_i1:
        st.markdown("#### 📊 Model Kıyaslama Özeti")
        st.dataframe(
            pd.DataFrame([
                {
                    "Model": "LVQ3 (Ölçeklemesiz · Tuzak)",
                    "Test Doğruluğu": f"%{met_ham['dogruluk']*100:.1f}",
                    "Makro F1": round(met_ham["makro_f1"], 3),
                    "Saklanan Vektör": len(lvq_ham.prototipler_),
                    "Tahmin Süresi (ms)": "—",
                },
                {
                    "Model": "⭐ LVQ3 (Min-Max Normalize)",
                    "Test Doğruluğu": f"%{met_norm['dogruluk']*100:.1f}",
                    "Makro F1": round(met_norm["makro_f1"], 3),
                    "Saklanan Vektör": len(lvq_norm.prototipler_),
                    "Tahmin Süresi (ms)": f"{lvq_ms:.3f}",
                },
                {
                    "Model": f"k-NN (k={knn_k} · Normalize)",
                    "Test Doğruluğu": f"%{met_knn['dogruluk']*100:.1f}",
                    "Makro F1": round(met_knn["makro_f1"], 3),
                    "Saklanan Vektör": len(X_eg_i),
                    "Tahmin Süresi (ms)": f"{knn_ms:.3f}",
                },
            ]),
            width="stretch",
            hide_index=True,
        )
        st.markdown("#### 🧩 Normalize LVQ3 Karışıklık Matrisi")
        st.dataframe(
            pd.DataFrame(
                met_norm["karisiklik_matrisi"],
                index=[f"Gerçek: {s}" for s in iris_sinif],
                columns=[f"Tahmin: {s}" for s in iris_sinif],
            ),
            width="stretch",
        )

    with col_i2:
        st.markdown("#### 🌼 Canlı Iris Çiçeği Tahmini (4 Özellik)")
        st.caption("Kendi çiçek ölçülerini (cm) gir, eğitilmiş LVQ3 modeli anında türünü tahmin etsin!")
        s_len = st.slider("Çanak Uzunluğu (cm)", 4.3, 7.9, 5.8, 0.1)
        s_wid = st.slider("Çanak Genişliği (cm)", 2.0, 4.4, 3.0, 0.1)
        p_len = st.slider("Taç Uzunluğu (cm)", 1.0, 6.9, 4.2, 0.1)
        p_wid = st.slider("Taç Genişliği (cm)", 0.1, 2.5, 1.3, 0.1)

        # Ölçekleyici ilk özelliği µm olarak öğrendiği için aynı dönüşümü uygula
        yeni_cicek = np.array([[s_len * 1000.0, s_wid, p_len, p_wid]])
        yeni_norm = olcek.transform(yeni_cicek)
        cicek_tahmin = int(lvq_norm.tahmin_et(yeni_norm)[0])
        mesafeler_i = LVQSiniflandirici.oklid_mesafeleri(yeni_norm[0], lvq_norm.prototipler_)
        en_yakin_i = int(np.argmin(mesafeler_i))
        st.success(
            f"🌸 Tahmin Edilen Tür: **{iris_sinif[cicek_tahmin]}** "
            f"(En yakın prototip: `W{en_yakin_i + 1}`, normalize Öklid mesafesi: `{mesafeler_i[en_yakin_i]:.3f}`)"
        )


# -----------------------------------------------------------------------------
# TAB 4: SIFIRDAN LVQ MANTIĞI (HIZLI REHBER)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("📚 Hiçbir Şey Bilmeyenler İçin 1 Dakikada LVQ")
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            """
            #### 1. Vektör ve Nicemleme Nedir?
            - **Vektör:** Bir nesnenin özelliklerinin sayısal kimlik kartıdır. Örneğin bir elma için `Tatlılık = 8, Ağırlık = 7` ise vektörü `(8, 7)` noktasıdır.
            - **Nicemleme (Quantization):** Binlerce farklı veriyi tek tek saklamak yerine onları özetleyen **birkaç temsilci (prototip)** seçmektir — tıpkı mağazaların milyonlarca farklı beden yerine **S, M, L** üretmesi gibi!

            #### 2. Okul Bahçesi Kaptanları Analojisi
            - Her grubun bahçede duran birer **Kaptanı (Prototipi)** vardır.
            - Yeni bir öğrenci geldiğinde hangi kaptana en yakınsa *"Sen o gruptansın"* denir.
            - **Doğru tahmin ettiysek:** Kaptan sevinir, öğrenciye doğru **bir adım yaklaşır (ÇEK)**.
            - **Yanlış tahmin ettiysek:** Kaptan *"Hata yaptım!"* der, öğrenciden **bir adım uzaklaşır (İT)**.
            """
        )
    with r2:
        st.markdown("#### 3. LVQ1 Altın Formülleri")
        st.markdown("**Öklid Mesafesi (En yakın kazanan prototipi bulma):**")
        st.latex(r"d(x, W_j) = \sqrt{\sum_{k=1}^{n} (x_k - W_{jk})^2}, \qquad c = \arg\min_j d(x, W_j)")
        st.markdown("**Doğru Tahmin ($C_c = T$) → Çek ($+\alpha$):**")
        st.latex(r"W_c^{\text{yeni}} = W_c + \alpha \cdot (x - W_c)")
        st.markdown("**Yanlış Tahmin ($C_c \neq T$) → İt ($-\alpha$):**")
        st.latex(r"W_c^{\text{yeni}} = W_c - \alpha \cdot (x - W_c)")

    st.divider()
    st.markdown("#### 4. Sık Karıştırılan Algoritmalarla Farkı")
    st.dataframe(
        pd.DataFrame([
            {"Algoritma": "⭐ LVQ", "Tür": "Denetimli", "Amaç": "Sınıflandırma", "Hafıza": "Az sayıda öğrenilmiş prototip", "Test Hızı": "Çok Hızlı"},
            {"Algoritma": "k-NN", "Tür": "Denetimli", "Amaç": "Sınıflandırma", "Hafıza": "Tüm ham eğitim verisi", "Test Hızı": "Yavaş (Büyük veride)"},
            {"Algoritma": "K-Means", "Tür": "Denetimsiz", "Amaç": "Kümeleme", "Hafıza": "K adet küme merkezi", "Test Hızı": "Hızlı"},
            {"Algoritma": "Kohonen SOM", "Tür": "Denetimsiz", "Amaç": "Görselleştirme / Harita", "Hafıza": "2D topolojik nöron ağı", "Test Hızı": "Hızlı"},
        ]),
        width="stretch",
        hide_index=True,
    )
