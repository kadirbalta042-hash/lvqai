"""
veri_setleri.py
===============
LVQ'nun nasıl çalıştığını farklı zorluk seviyelerinde göstermek için 4 veri seti:

  1. sunum_ornek_verisi() : Sunumdaki birebir 2 adımlık Elma-Limon el hesabı
  2. elma_limon_seti()    : 160 meyveden oluşan gerçekçi 2B meyve sınıflandırma seti
  3. iki_ay_seti()        : Doğrusal olmayan (kavisli) İki Ay (Two Moons) veri seti
  4. iris_veri_seti()     : Klasik Fisher Iris çiçeği veri seti (150 örnek, 3 sınıf, 4 özellik)
                            + ölçekleme etkisini göstermek için gerçekçi farklı birim versiyonu
"""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np


def sunum_ornek_verisi() -> Dict[str, object]:
    """
    Sunumdaki Slayt 9–12'de elle çözülen örneğin birebir sayıları:
      - Başlangıç: W1 (Elma) = (6, 6), W2 (Limon) = (2, 4), α = 0.2
      - Veri 1: x1 = (8, 7) [Elma]  -> Doğru tahmin -> W1 = (6.4, 6.2)
      - Veri 2: x2 = (5, 5) [Limon] -> Yanlış tahmin -> W1 = (6.68, 6.44)
      - Test  : x_test = (3.0, 4.5) -> Tahmin: Limon
    """
    return {
        "X_egitim": np.array([[8.0, 7.0], [5.0, 5.0]]),
        "y_egitim": np.array([0, 1]),  # 0: Elma, 1: Limon
        "baslangic_prototipleri": np.array([[6.0, 6.0], [2.0, 4.0]]),
        "baslangic_etiketleri": np.array([0, 1]),
        "X_test": np.array([[3.0, 4.5]]),
        "sinif_isimleri": ["Elma", "Limon"],
        "ozellik_isimleri": ["Tatlılık (0–10)", "Ağırlık Ölçeği (0–10)"],
        "alpha": 0.2,
    }


def elma_limon_seti(n_ornek: int = 160, tohum: int = 42) -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Tatlılık (0–10) ve Ağırlık Ölçeği (0–10) özelliklerine göre
    hafifçe iç içe geçmiş gerçekçi Elma (0) ve Limon (1) veri seti.
    """
    rng = np.random.default_rng(tohum)
    yari = n_ornek // 2

    # Elmalar: Daha tatlı (ortalama 7.3) ve daha ağır (ortalama 6.8)
    elma = rng.normal(loc=[7.3, 6.8], scale=[1.25, 1.30], size=(yari, 2))
    # Limonlar: Daha ekşi (ortalama 3.1) ve daha hafif (ortalama 3.9)
    limon = rng.normal(loc=[3.1, 3.9], scale=[1.25, 1.35], size=(n_ornek - yari, 2))

    X = np.clip(np.vstack([elma, limon]), 0.4, 9.6)
    y = np.array([0] * yari + [1] * (n_ornek - yari), dtype=int)

    # Karıştır
    sira = rng.permutation(len(X))
    return X[sira], y[sira], ["Elma", "Limon"], ["Tatlılık (0–10)", "Ağırlık Ölçeği (0–10)"]


def uc_sinifli_meyve_seti(n_ornek: int = 150, tohum: int = 42) -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    LVQ'nun doğal çoklu sınıf (multi-class) ayrım gücünü göstermek için
    3 sınıflı (Elma, Limon, Üzüm) 2B veri seti.
    """
    rng = np.random.default_rng(tohum)
    parca = n_ornek // 3

    elma = rng.normal(loc=[7.6, 7.3], scale=[0.95, 0.95], size=(parca, 2))
    limon = rng.normal(loc=[2.6, 6.5], scale=[0.95, 0.95], size=(parca, 2))
    uzum = rng.normal(loc=[5.2, 2.4], scale=[1.05, 0.90], size=(n_ornek - 2 * parca, 2))

    X = np.clip(np.vstack([elma, limon, uzum]), 0.4, 9.6)
    y = np.array([0] * parca + [1] * parca + [2] * (n_ornek - 2 * parca), dtype=int)
    sira = rng.permutation(len(X))
    return X[sira], y[sira], ["Elma", "Limon", "Üzüm"], ["Tatlılık (0–10)", "Ağırlık Ölçeği (0–10)"]


def iki_ay_seti(n_ornek: int = 240, gurultu: float = 0.16, tohum: int = 7) -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Doğrusal olmayan (kavisli) İki Ay (Two Moons) veri seti.
    Tek bir düz çizgiyle ayrılamaz; bu yüzden LVQ'da sınıf başına birden fazla
    prototip kullanmanın (örn. 1 vs 4 prototip) gücünü mükemmel gösterir!
    """
    rng = np.random.default_rng(tohum)
    yari = n_ornek // 2

    t1 = np.linspace(0, np.pi, yari)
    ay1 = np.column_stack([np.cos(t1), np.sin(t1)])

    t2 = np.linspace(0, np.pi, n_ornek - yari)
    ay2 = np.column_stack([1.0 - np.cos(t2), 0.45 - np.sin(t2)])

    X = np.vstack([ay1, ay2]) + rng.normal(0, gurultu, size=(n_ornek, 2))
    y = np.array([0] * yari + [1] * (n_ornek - yari), dtype=int)
    sira = rng.permutation(n_ornek)
    return X[sira], y[sira], ["Üst Ay (Sınıf 0)", "Alt Ay (Sınıf 1)"], ["Özellik x₁", "Özellik x₂"]


def iris_veri_seti() -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Klasik Fisher Iris Çiçeği Veri Seti (150 örnek, 3 sınıf, 4 özellik).
    Tamamen çevrimdışı çalışması için doğrudan gömülüdür.
    Özellikler: Çanak Yaprak Uzunluğu/Genişliği, Taç Yaprak Uzunluğu/Genişliği (cm).
    Sınıflar : 0 = Iris Setosa, 1 = Iris Versicolor, 2 = Iris Virginica.
    """
    # Gerçek Fisher Iris (1936) 150 satırlık veri seti
    veri = [
        # --- Iris Setosa (50) ---
        [5.1,3.5,1.4,0.2,0],[4.9,3.0,1.4,0.2,0],[4.7,3.2,1.3,0.2,0],[4.6,3.1,1.5,0.2,0],[5.0,3.6,1.4,0.2,0],
        [5.4,3.9,1.7,0.4,0],[4.6,3.4,1.4,0.3,0],[5.0,3.4,1.5,0.2,0],[4.4,2.9,1.4,0.2,0],[4.9,3.1,1.5,0.1,0],
        [5.4,3.7,1.5,0.2,0],[4.8,3.4,1.6,0.2,0],[4.8,3.0,1.4,0.1,0],[4.3,3.0,1.1,0.1,0],[5.8,4.0,1.2,0.2,0],
        [5.7,4.4,1.5,0.4,0],[5.4,3.9,1.3,0.4,0],[5.1,3.5,1.4,0.3,0],[5.7,3.8,1.7,0.3,0],[5.1,3.8,1.5,0.3,0],
        [5.4,3.4,1.7,0.2,0],[5.1,3.7,1.5,0.4,0],[4.6,3.6,1.0,0.2,0],[5.1,3.3,1.7,0.5,0],[4.8,3.4,1.9,0.2,0],
        [5.0,3.0,1.6,0.2,0],[5.0,3.4,1.6,0.4,0],[5.2,3.5,1.5,0.2,0],[5.2,3.4,1.4,0.2,0],[4.7,3.2,1.6,0.2,0],
        [4.8,3.1,1.6,0.2,0],[5.4,3.4,1.5,0.4,0],[5.2,4.1,1.5,0.1,0],[5.5,4.2,1.4,0.2,0],[4.9,3.1,1.5,0.2,0],
        [5.0,3.2,1.2,0.2,0],[5.5,3.5,1.3,0.2,0],[4.9,3.6,1.4,0.1,0],[4.4,3.0,1.3,0.2,0],[5.1,3.4,1.5,0.2,0],
        [5.0,3.5,1.3,0.3,0],[4.5,2.3,1.3,0.3,0],[4.4,3.2,1.3,0.2,0],[5.0,3.5,1.6,0.6,0],[5.1,3.8,1.9,0.4,0],
        [4.8,3.0,1.4,0.3,0],[5.1,3.8,1.6,0.2,0],[4.6,3.2,1.4,0.2,0],[5.3,3.7,1.5,0.2,0],[5.0,3.3,1.4,0.2,0],
        # --- Iris Versicolor (50) ---
        [7.0,3.2,4.7,1.4,1],[6.4,3.2,4.5,1.5,1],[6.9,3.1,4.9,1.5,1],[5.5,2.3,4.0,1.3,1],[6.5,2.8,4.6,1.5,1],
        [5.7,2.8,4.5,1.3,1],[6.3,3.3,4.7,1.6,1],[4.9,2.4,3.3,1.0,1],[6.6,2.9,4.6,1.3,1],[5.2,2.7,3.9,1.4,1],
        [5.0,2.0,3.5,1.0,1],[5.9,3.0,4.2,1.5,1],[6.0,2.2,4.0,1.0,1],[6.1,2.9,4.7,1.4,1],[5.6,2.9,3.6,1.3,1],
        [6.7,3.1,4.4,1.4,1],[5.6,3.0,4.5,1.5,1],[5.8,2.7,4.1,1.0,1],[6.2,2.2,4.5,1.5,1],[5.6,2.5,3.9,1.1,1],
        [5.9,3.2,4.8,1.8,1],[6.1,2.8,4.0,1.3,1],[6.3,2.5,4.9,1.5,1],[6.1,2.8,4.7,1.2,1],[6.4,2.9,4.3,1.3,1],
        [6.6,3.0,4.4,1.4,1],[6.8,2.8,4.8,1.4,1],[6.7,3.0,5.0,1.7,1],[6.0,2.9,4.5,1.5,1],[5.7,2.6,3.5,1.0,1],
        [5.5,2.4,3.8,1.1,1],[5.5,2.4,3.7,1.0,1],[5.8,2.7,3.9,1.2,1],[6.0,2.7,5.1,1.6,1],[5.4,3.0,4.5,1.5,1],
        [6.0,3.4,4.5,1.6,1],[6.7,3.1,4.7,1.5,1],[6.3,2.3,4.4,1.3,1],[5.6,3.0,4.1,1.3,1],[5.5,2.5,4.0,1.3,1],
        [5.5,2.6,4.4,1.2,1],[6.1,3.0,4.6,1.4,1],[5.8,2.6,4.0,1.2,1],[5.0,2.3,3.3,1.0,1],[5.6,2.7,4.2,1.3,1],
        [5.7,3.0,4.2,1.2,1],[5.7,2.9,4.2,1.3,1],[6.2,2.9,4.3,1.3,1],[5.1,2.5,3.0,1.1,1],[5.7,2.8,4.1,1.3,1],
        # --- Iris Virginica (50) ---
        [6.3,3.3,6.0,2.5,2],[5.8,2.7,5.1,1.9,2],[7.1,3.0,5.9,2.1,2],[6.3,2.9,5.6,1.8,2],[6.5,3.0,5.8,2.2,2],
        [7.6,3.0,6.6,2.1,2],[4.9,2.5,4.5,1.7,2],[7.3,2.9,6.3,1.8,2],[6.7,2.5,5.8,1.8,2],[7.2,3.6,6.1,2.5,2],
        [6.5,3.2,5.1,2.0,2],[6.4,2.7,5.3,1.9,2],[6.8,3.0,5.5,2.1,2],[5.7,2.5,5.0,2.0,2],[5.8,2.8,5.1,2.4,2],
        [6.4,3.2,5.3,2.3,2],[6.5,3.0,5.5,1.8,2],[7.7,3.8,6.7,2.2,2],[7.7,2.6,6.9,2.3,2],[6.0,2.2,5.0,1.5,2],
        [6.9,3.2,5.7,2.3,2],[5.6,2.8,4.9,2.0,2],[7.7,2.8,6.7,2.0,2],[6.3,2.7,4.9,1.8,2],[6.7,3.3,5.7,2.1,2],
        [7.2,3.2,6.0,1.8,2],[6.2,2.8,4.8,1.8,2],[6.1,3.0,4.9,1.8,2],[6.4,2.8,5.6,2.1,2],[7.2,3.0,5.8,1.6,2],
        [7.4,2.8,6.1,1.9,2],[7.9,3.8,6.4,2.0,2],[6.4,2.8,5.6,2.2,2],[6.3,2.8,5.1,1.5,2],[6.1,2.6,5.6,1.4,2],
        [7.7,3.0,6.1,2.3,2],[6.3,3.4,5.6,2.4,2],[6.4,3.1,5.5,1.8,2],[6.0,3.0,4.8,1.8,2],[6.9,3.1,5.4,2.1,2],
        [6.7,3.1,5.6,2.4,2],[6.9,3.1,5.1,2.3,2],[5.8,2.7,5.1,1.9,2],[6.8,3.2,5.9,2.3,2],[6.7,3.3,5.7,2.5,2],
        [6.7,3.0,5.2,2.3,2],[6.3,2.5,5.0,1.9,2],[6.5,3.0,5.2,2.0,2],[6.2,3.4,5.4,2.3,2],[5.9,3.0,5.1,1.8,2],
    ]
    dizi = np.array(veri, dtype=float)
    X = dizi[:, :4]
    y = dizi[:, 4].astype(int)
    sinif_isimleri = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]
    ozellik_isimleri = [
        "Çanak Uzunluğu (cm)",
        "Çanak Genişliği (cm)",
        "Taç Uzunluğu (cm)",
        "Taç Genişliği (cm)",
    ]
    return X, y, sinif_isimleri, ozellik_isimleri


def olceksiz_tuzak_verisi(X_iris: np.ndarray) -> np.ndarray:
    """
    Normalizasyonun neden HAYATİ olduğunu göstermek için Iris'in ilk özelliğini
    santimetreden mikrometreye (x1000) çevirir — yani tek bir sütun büyük ölçekli olur!
    """
    X_bozuk = X_iris.copy()
    X_bozuk[:, 0] = X_bozuk[:, 0] * 1000.0  # Örn: 5.1 cm -> 5100 µm
    return X_bozuk
