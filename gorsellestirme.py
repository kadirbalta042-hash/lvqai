"""
gorsellestirme.py
=================
LVQ projesinin tüm deney sonuçlarını ve öğrenme adımlarını yüksek çözünürlüklü
(200 DPI) anlaşılır grafikler halinde 'ciktilar/' klasörüne kaydeder.
"""

from __future__ import annotations
import os
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from lvq_algoritma import AdimKaydi, LVQSiniflandirici

# Modern, temiz grafik stilleri
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.1,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

RENKLER_NOKTA = ["#EF4444", "#F59E0B", "#2563EB"]
RENKLER_BOLGE = ["#FEE2E2", "#FEF3C7", "#DBEAFE"]
RENKLER_YILDIZ = ["#B91C1C", "#B45309", "#1D4ED8"]


def _voronoi_arkaplan_ciz(ax, prototipler: np.ndarray, etiketler: np.ndarray, xlim, ylim, cozunurluk: int = 240):
    """2B uzayı her noktanın en yakın prototipine göre Voronoi bölgelerine boyar."""
    xx, yy = np.meshgrid(
        np.linspace(xlim[0], xlim[1], cozunurluk),
        np.linspace(ylim[0], ylim[1], cozunurluk),
    )
    izgara = np.c_[xx.ravel(), yy.ravel()]
    fark = izgara[:, np.newaxis, :] - prototipler[np.newaxis, :, :]
    mesafe = np.sum(fark ** 2, axis=2)
    en_yakin_sinif = etiketler[np.argmin(mesafe, axis=1)].reshape(xx.shape)

    n_sinif = int(np.max(etiketler)) + 1
    cmap = ListedColormap(RENKLER_BOLGE[:n_sinif])
    ax.contourf(xx, yy, en_yakin_sinif, levels=np.arange(-0.5, n_sinif + 0.5, 1), cmap=cmap, alpha=0.68, zorder=0)
    # Karar sınırı çizgisi
    ax.contour(xx, yy, en_yakin_sinif, levels=np.arange(0.5, n_sinif, 1), colors="#4F46E5", linewidths=2.0, linestyles="--", zorder=2)


# =============================================================================
# GRAFİK 1: SUNUMDAKİ 2 ADIMLI ELMA-LİMON ÇEK / İT GÖSTERİMİ
# =============================================================================

def grafik_adim_adim_cek_it(
    baslangic_p: np.ndarray,
    etiketler: np.ndarray,
    kayitlar: List[AdimKaydi],
    x_test: np.ndarray,
    cikti_yolu: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=200)
    fig.suptitle(
        "LVQ1 Adım Adım Çalışma Mantığı: Doğruysa ÇEK (+α), Yanlışsa İT (−α)",
        fontsize=15, fontweight="bold", color="#0F172A", y=0.98
    )
    xlim, ylim = (0, 10), (0, 10)

    # Panel 1: Başlangıç
    ax = axes[0]
    _voronoi_arkaplan_ciz(ax, baslangic_p, etiketler, xlim, ylim)
    ax.scatter(baslangic_p[0, 0], baslangic_p[0, 1], marker="*", s=380, c=RENKLER_NOKTA[0], edgecolors="#7F1D1D", linewidths=1.8, zorder=5, label="W₁ (Elma)")
    ax.scatter(baslangic_p[1, 0], baslangic_p[1, 1], marker="*", s=380, c=RENKLER_NOKTA[1], edgecolors="#78350F", linewidths=1.8, zorder=5, label="W₂ (Limon)")
    ax.annotate("W₁ (6.0, 6.0)", (6.0, 6.0), xytext=(4.8, 7.0), fontsize=9.5, fontweight="bold", color="#991B1B")
    ax.annotate("W₂ (2.0, 4.0)", (2.0, 4.0), xytext=(0.8, 2.7), fontsize=9.5, fontweight="bold", color="#92400E")
    ax.set_title("Başlangıç Durumu (Eğitim Öncesi)", fontsize=11.5, fontweight="bold", color="#1E293B", pad=10)

    # Panel 2: Adım 1 (Çek)
    k1 = kayitlar[0]
    p_sonra1 = baslangic_p.copy()
    p_sonra1[k1.kazanan_indeks] = k1.yeni_prototip
    ax = axes[1]
    _voronoi_arkaplan_ciz(ax, p_sonra1, etiketler, xlim, ylim)
    ax.scatter(k1.x[0], k1.x[1], s=150, c=RENKLER_NOKTA[0], edgecolors="#FFFFFF", linewidths=2, zorder=6)
    ax.annotate("x¹ (8, 7) [Elma]", (k1.x[0], k1.x[1]), xytext=(6.6, 8.0), fontsize=9.5, fontweight="bold", color="#991B1B")
    ax.scatter(k1.eski_prototip[0], k1.eski_prototip[1], marker="*", s=260, c="#FCA5A5", edgecolors="#DC2626", linewidths=1.2, alpha=0.75, zorder=4)
    ax.scatter(p_sonra1[0, 0], p_sonra1[0, 1], marker="*", s=380, c=RENKLER_NOKTA[0], edgecolors="#065F46", linewidths=2, zorder=5)
    ax.scatter(p_sonra1[1, 0], p_sonra1[1, 1], marker="*", s=380, c=RENKLER_NOKTA[1], edgecolors="#78350F", linewidths=1.8, zorder=5)
    ax.annotate(
        "", xy=(p_sonra1[0, 0], p_sonra1[0, 1]), xytext=(k1.eski_prototip[0], k1.eski_prototip[1]),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.55", color="#059669", lw=3), zorder=7
    )
    ax.text(5.4, 4.3, "Doğru Tahmin!\nW₁ → (6.40, 6.20)\n(+α Çekildi)", fontsize=9.2, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECFDF5", edgecolor="#10B981"))
    ax.set_title("Adım 1: x¹=(8,7) Elma → ÇEK (+α)", fontsize=11.5, fontweight="bold", color="#047857", pad=10)

    # Panel 3: Adım 2 (İt) + Test noktası
    k2 = kayitlar[1]
    p_sonra2 = p_sonra1.copy()
    p_sonra2[k2.kazanan_indeks] = k2.yeni_prototip
    ax = axes[2]
    _voronoi_arkaplan_ciz(ax, p_sonra2, etiketler, xlim, ylim)
    ax.scatter(k2.x[0], k2.x[1], s=150, c=RENKLER_NOKTA[1], edgecolors="#FFFFFF", linewidths=2, zorder=6)
    ax.annotate("x² (5, 5) [Limon!]", (k2.x[0], k2.x[1]), xytext=(2.2, 6.1), fontsize=9.5, fontweight="bold", color="#B45309")
    ax.scatter(k2.eski_prototip[0], k2.eski_prototip[1], marker="*", s=260, c="#FCA5A5", edgecolors="#DC2626", linewidths=1.2, alpha=0.75, zorder=4)
    ax.scatter(p_sonra2[0, 0], p_sonra2[0, 1], marker="*", s=380, c=RENKLER_NOKTA[0], edgecolors="#991B1B", linewidths=2, zorder=5)
    ax.scatter(p_sonra2[1, 0], p_sonra2[1, 1], marker="*", s=380, c=RENKLER_NOKTA[1], edgecolors="#78350F", linewidths=1.8, zorder=5)
    ax.annotate(
        "", xy=(p_sonra2[0, 0] + 0.85, p_sonra2[0, 1] + 0.72), xytext=(k2.eski_prototip[0], k2.eski_prototip[1]),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.55", color="#DC2626", lw=3), zorder=7
    )
    # Test noktası
    ax.scatter(x_test[0, 0], x_test[0, 1], s=140, c="#2563EB", marker="D", edgecolors="#FFFFFF", linewidths=1.8, zorder=6)
    ax.annotate("Test (3, 4.5)\n→ Limon!", (x_test[0, 0], x_test[0, 1]), xytext=(0.6, 5.2), fontsize=8.8, fontweight="bold", color="#1E40AF",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#3B82F6"))
    ax.text(5.4, 2.0, "Yanlış Tahmin!\nW₁ → (6.68, 6.44)\n(−α İtildi)", fontsize=9.2, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor="#EF4444"))
    ax.set_title("Adım 2: x²=(5,5) Limon → İT (−α)", fontsize=11.5, fontweight="bold", color="#B91C1C", pad=10)

    for ax in axes:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Tatlılık (x₁)", fontsize=10, fontweight="bold", color="#334155")
        ax.set_ylabel("Ağırlık Ölçeği (x₂)", fontsize=10, fontweight="bold", color="#334155")
        ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(cikti_yolu, dpi=200)
    plt.close(fig)


# =============================================================================
# GRAFİK 2: VORONOİ KARAR SINIRININ VE PROTOTİP İZLERİNİN EVRİMİ
# =============================================================================

def grafik_voronoi_evrimi(
    X: np.ndarray,
    y: np.ndarray,
    model: LVQSiniflandirici,
    sinif_isimleri: List[str],
    cikti_yolu: str,
) -> None:
    turlar = [0, 1, 5, len(model.prototip_gecmisi_) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=200)
    fig.suptitle(
        "LVQ Eğitimi Boyunca Prototiplerin Yürüyüşü ve Voronoi Sınırının Oturması",
        fontsize=15, fontweight="bold", color="#0F172A", y=0.98
    )
    xlim, ylim = (0, 10), (0, 10)
    assert model.prototip_etiketleri_ is not None

    for ax, t in zip(axes, turlar):
        p_t = model.prototip_gecmisi_[t]
        _voronoi_arkaplan_ciz(ax, p_t, model.prototip_etiketleri_, xlim, ylim)

        for sinif in np.unique(y):
            m = y == sinif
            ax.scatter(X[m, 0], X[m, 1], s=32, c=RENKLER_NOKTA[sinif], edgecolors="#FFFFFF", linewidths=0.7, alpha=0.88, zorder=3,
                       label=sinif_isimleri[sinif] if t == 0 else None)

        # Prototip yörünge izi (0 -> t arası nasıl yürüdü?)
        if t > 0:
            izler = np.array(model.prototip_gecmisi_[: t + 1])  # (t+1, M, 2)
            for j in range(izler.shape[1]):
                ax.plot(izler[:, j, 0], izler[:, j, 1], color="#0F172A", lw=1.8, linestyle="-", alpha=0.75, zorder=4)
                ax.scatter(izler[0, j, 0], izler[0, j, 1], s=40, c="#FFFFFF", edgecolors="#0F172A", lw=1.2, zorder=4)

        for j, (px, py) in enumerate(p_t):
            s_etk = model.prototip_etiketleri_[j]
            ax.scatter(px, py, marker="*", s=340, c=RENKLER_YILDIZ[s_etk], edgecolors="#FFFFFF", linewidths=1.5, zorder=6)

        acc = model.dogruluk_gecmisi_[t] * 100
        ax.set_title(f"Tur (Epoch) {t} · Doğruluk: %{acc:.1f}", fontsize=11, fontweight="bold", color="#1E293B")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Tatlılık (x₁)", fontsize=9.5, color="#334155")
        if t == 0:
            ax.set_ylabel("Ağırlık (x₂)", fontsize=9.5, color="#334155")
            ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
        ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(cikti_yolu, dpi=200)
    plt.close(fig)


# =============================================================================
# GRAFİK 3: LVQ1 vs LVQ2.1 vs LVQ3 KARŞILAŞTIRMASI
# =============================================================================

def grafik_varyant_karsilastirma(
    X_egitim: np.ndarray,
    y_egitim: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    modeller: Dict[str, LVQSiniflandirici],
    cikti_yolu: str,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8), dpi=200)
    fig.suptitle(
        "LVQ Ailesi Karşılaştırması: LVQ1 vs LVQ2.1 vs LVQ3 (Karar Sınırları ve Öğrenme Eğrileri)",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98
    )
    xlim, ylim = (0, 10), (0, 10)
    renk_egri = {"LVQ1": "#2563EB", "LVQ2.1": "#7C3AED", "LVQ3": "#10B981"}

    for ax, (ad, model) in zip(axes[:3], modeller.items()):
        assert model.prototipler_ is not None and model.prototip_etiketleri_ is not None
        _voronoi_arkaplan_ciz(ax, model.prototipler_, model.prototip_etiketleri_, xlim, ylim)
        for s in np.unique(y_test):
            m = y_test == s
            ax.scatter(X_test[m, 0], X_test[m, 1], s=42, c=RENKLER_NOKTA[s], edgecolors="#FFFFFF", lw=0.8, zorder=3)
        for j, (px, py) in enumerate(model.prototipler_):
            etk = model.prototip_etiketleri_[j]
            ax.scatter(px, py, marker="*", s=340, c=RENKLER_YILDIZ[etk], edgecolors="#FFFFFF", lw=1.5, zorder=5)
        test_acc = model.dogruluk(X_test, y_test) * 100
        ax.set_title(f"{ad} · Test Doğruluğu: %{test_acc:.1f}", fontsize=11.5, fontweight="bold", color=renk_egri[ad])
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Tatlılık (x₁)", fontsize=9.5)
        ax.set_ylabel("Ağırlık (x₂)", fontsize=9.5)
        ax.grid(True)

    # 4. Panel: Eğitim Doğruluk Eğrileri
    ax = axes[3]
    for ad, model in modeller.items():
        turlar = np.arange(len(model.dogruluk_gecmisi_))
        ax.plot(turlar, np.array(model.dogruluk_gecmisi_) * 100, label=ad, color=renk_egri[ad], lw=2.4)
    ax.set_title("Eğitim Doğruluğu Evrimi (%)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Tur (Epoch)", fontsize=9.5)
    ax.set_ylabel("Doğruluk (%)", fontsize=9.5)
    ax.set_ylim(50, 102)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(cikti_yolu, dpi=200)
    plt.close(fig)


# =============================================================================
# GRAFİK 4: DOĞRUSAL OLMAYAN İKİ AY VERİSİNDE ÇOKLU PROTOTİP GÜCÜ
# =============================================================================

def grafik_coklu_prototip_aylar(
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_az: LVQSiniflandirici,
    model_cok: LVQSiniflandirici,
    cikti_yolu: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    fig.suptitle(
        "Çoklu Prototipin Gücü: Doğrusal Olmayan (Kavisli) İki Ay Veri Seti",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98
    )
    xlim = (X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5)
    ylim = (X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5)

    paneller = [
        (axes[0], model_az, "Sınıf Başına 1 Prototip (Toplam 2 Yıldız)\nTek Düz Çizgi Kavisli Veriyi Ayıramaz!"),
        (axes[1], model_cok, "Sınıf Başına 4 Prototip (Toplam 8 Yıldız)\nVoronoi Parçaları Kavisli Sınırı Mükemmel Çizer!"),
    ]
    for ax, model, baslik in paneller:
        assert model.prototipler_ is not None and model.prototip_etiketleri_ is not None
        _voronoi_arkaplan_ciz(ax, model.prototipler_, model.prototip_etiketleri_, xlim, ylim)
        for s in np.unique(y_test):
            m = y_test == s
            ax.scatter(X_test[m, 0], X_test[m, 1], s=48, c=RENKLER_NOKTA[s], edgecolors="#FFFFFF", lw=0.8, zorder=3)
        for j, (px, py) in enumerate(model.prototipler_):
            etk = model.prototip_etiketleri_[j]
            ax.scatter(px, py, marker="*", s=340, c=RENKLER_YILDIZ[etk], edgecolors="#FFFFFF", lw=1.6, zorder=5)
        acc = model.dogruluk(X_test, y_test) * 100
        ax.set_title(f"{baslik}\nTest Doğruluğu: %{acc:.1f}", fontsize=11, fontweight="bold", color="#1E293B", pad=10)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Özellik x₁", fontsize=10)
        ax.set_ylabel("Özellik x₂", fontsize=10)
        ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(cikti_yolu, dpi=200)
    plt.close(fig)


# =============================================================================
# GRAFİK 5: GERÇEK IRIS VERİ SETİ (NORMALİZASYON + KARIŞIKLIK MATRİSİ + k-NN)
# =============================================================================

def grafik_iris_analizi(
    olceksiz_acc: float,
    olcekli_acc: float,
    cm: np.ndarray,
    sinif_isimleri: List[str],
    lvq_sure_ms: float,
    knn_sure_ms: float,
    lvq_bellek: int,
    knn_bellek: int,
    cikti_yolu: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=200)
    fig.suptitle(
        "Gerçek Dünya Testi — Fisher Iris (3 Sınıf, 4 Özellik): Normalizasyon, Hata Matrisi ve k-NN Kıyaslaması",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.98
    )

    # Panel A: Normalizasyon Etkisi
    ax = axes[0]
    barlar = ax.bar(
        ["Ölçeklemesiz\n(Bozuk Birim: µm vs cm)", "Min-Max Normalizasyon\n(Tüm Özellikler [0, 1])"],
        [olceksiz_acc * 100, olcekli_acc * 100],
        color=["#EF4444", "#10B981"],
        width=0.52,
        edgecolor="#0F172A",
        linewidth=1.1,
    )
    for b in barlar:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 2.2, f"%{h:.1f}", ha="center", fontsize=12, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Test Doğruluğu (%)", fontsize=10, fontweight="bold")
    ax.set_title("A) Normalizasyon Neden Şart?", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax.grid(axis="y")

    # Panel B: Confusion Matrix Heatmap
    ax = axes[1]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() + 1)
    kisa_ad = ["Setosa", "Versicolor", "Virginica"]
    ax.set_xticks(range(len(kisa_ad)))
    ax.set_yticks(range(len(kisa_ad)))
    ax.set_xticklabels(kisa_ad, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(kisa_ad, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("LVQ Tahmini", fontsize=10, fontweight="bold")
    ax.set_ylabel("Gerçek Sınıf", fontsize=10, fontweight="bold")
    ax.set_title("B) Iris Test Karışıklık Matrisi", fontsize=11.5, fontweight="bold", color="#1E293B")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center", fontsize=13, fontweight="bold",
                    color="#FFFFFF" if val > cm.max() * 0.5 else "#0F172A")

    # Panel C: LVQ vs k-NN Bellek (Saklanan Vektör Sayısı) & Hız
    ax = axes[2]
    kategoriler = [f"LVQ3\n({lvq_bellek} Prototip)", f"k-NN (k=3)\n({knn_bellek} Eğitim Verisi)"]
    bellekler = [lvq_bellek, knn_bellek]
    barlar = ax.bar(kategoriler, bellekler, color=["#2563EB", "#94A3B8"], width=0.50, edgecolor="#0F172A", linewidth=1.1)
    for b, sure in zip(barlar, [lvq_sure_ms, knn_sure_ms]):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 3.5, f"{int(h)} vektör\n({sure:.3f} ms)", ha="center", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, max(bellekler) * 1.28)
    ax.set_ylabel("Hafızada Saklanan Vektör Sayısı", fontsize=10, fontweight="bold")
    ax.set_title("C) Bellek & Hız: LVQ vs k-NN", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax.grid(axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(cikti_yolu, dpi=200)
    plt.close(fig)
