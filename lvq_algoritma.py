"""
lvq_algoritma.py
================
Sıfırdan (Pure NumPy) Öğrenen Vektör Nicemleme (Learning Vector Quantization)
Uygulaması: LVQ1, LVQ2.1 ve LVQ3 algoritmaları.

Hiçbir hazır LVQ kütüphanesi kullanılmadan, her matematiksel adım açık ve
eğitici olacak şekilde yazılmıştır.

İçerik:
  - MinMaxOlcekleyici : Veri sızıntısını (data leakage) önleyen 0-1 ölçekleyici
  - LVQSiniflandirici : LVQ1, LVQ2.1 ve LVQ3 destekli, adım adım kayıt tutan sınıf
  - BasitKNN          : LVQ ile hız/bellek kıyaslaması için temel k-NN referansı
  - metrik_hesapla    : Doğruluk, Makro F1 ve Karışıklık Matrisi (Confusion Matrix)
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# =============================================================================
# 1. ÖZELLİK ÖLÇEKLENDİRME (MİN-MAKS NORMALİZASYON)
# =============================================================================

class MinMaxOlcekleyici:
    """
    Her özelliği [0, 1] aralığına ölçekler.

    ÖNEMLİ MAKİNE ÖĞRENMESİ KURALI:
    fit() metodu YALNIZCA eğitim verisinde (X_train) çağrılmalıdır.
    Test verisi (X_test) ise eğitimden öğrenilen min/max ile transform() edilir.
    Böylece veri sızıntısı (data leakage) oluşmaz!
    """

    def __init__(self) -> None:
        self.min_: Optional[np.ndarray] = None
        self.aralik_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "MinMaxOlcekleyici":
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        maks = X.max(axis=0)
        self.aralik_ = np.where(maks - self.min_ == 0, 1.0, maks - self.min_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.aralik_ is None:
            raise RuntimeError("Önce fit(X_train) metodunu çağırmalısınız!")
        X = np.asarray(X, dtype=float)
        return (X - self.min_) / self.aralik_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# =============================================================================
# 2. ADIM ADIM İZLEME KAYDI (EĞİTİMİ ŞEFFAF GÖRMEK İÇİN)
# =============================================================================

@dataclass
class AdimKaydi:
    """Tek bir eğitim örneğinin prototipleri nasıl hareket ettirdiğini saklar."""
    adim_no: int
    tur: int
    x: np.ndarray
    gercek_sinif: int
    kazanan_indeks: int
    kazanan_sinif: int
    mesafeler: np.ndarray
    dogru_mu: bool
    islem: str  # "CEK (+α)", "IT (-α)", "LVQ2.1 CIFT", "LVQ3 DENGE", "GUNCELLEME YOK"
    eski_prototip: np.ndarray
    yeni_prototip: np.ndarray
    ikinci_indeks: Optional[int] = None
    eski_ikinci: Optional[np.ndarray] = None
    yeni_ikinci: Optional[np.ndarray] = None
    alpha: float = 0.0


# =============================================================================
# 3. SIFIRDAN LVQ SINIFLANDIRICI (LVQ1, LVQ2.1, LVQ3)
# =============================================================================

class LVQSiniflandirici:
    """
    Öğrenen Vektör Nicemleme (LVQ1 / LVQ2.1 / LVQ3) sınıflandırıcısı.

    Parametreler
    ------------
    sinif_basi_prototip : int
        Her sınıfı kaç tane temsilci (prototip) vektörün temsil edeceği.
    ogrenme_orani : float
        Başlangıç adım boyu (α). Örn: 0.1 veya 0.2.
    tur_sayisi : int
        Eğitim verisi üzerinden kaç kez geçileceği (epoch).
    varyant : str
        "LVQ1", "LVQ2.1" veya "LVQ3".
    pencere : float
        LVQ2.1 ve LVQ3 için sınır pencere genişliği w (genelde 0.2 – 0.35).
    epsilon : float
        LVQ3 için her iki yakın prototip de doğru sınıftayken uygulanan denge çarpanı.
    alpha_azalt : bool
        True ise öğrenme oranı α her turda doğrusal olarak 0'a doğru küçülür.
    rastgele_tohum : int
        Tekrarlanabilir (deterministik) sonuçlar için tohum değeri.
    """

    def __init__(
        self,
        sinif_basi_prototip: int = 2,
        ogrenme_orani: float = 0.15,
        tur_sayisi: int = 30,
        varyant: str = "LVQ1",
        pencere: float = 0.30,
        epsilon: float = 0.15,
        alpha_azalt: bool = True,
        rastgele_tohum: int = 42,
    ) -> None:
        if varyant not in ("LVQ1", "LVQ2.1", "LVQ3"):
            raise ValueError("varyant yalnızca 'LVQ1', 'LVQ2.1' veya 'LVQ3' olabilir.")
        self.sinif_basi_prototip = sinif_basi_prototip
        self.ogrenme_orani = ogrenme_orani
        self.tur_sayisi = tur_sayisi
        self.varyant = varyant
        self.pencere = pencere
        self.epsilon = epsilon
        self.alpha_azalt = alpha_azalt
        self.rastgele_tohum = rastgele_tohum

        # Eğitimle doldurulacak alanlar
        self.prototipler_: Optional[np.ndarray] = None
        self.prototip_etiketleri_: Optional[np.ndarray] = None
        self.siniflar_: Optional[np.ndarray] = None

        # İzleme geçmişi (görselleştirme ve analiz için)
        self.prototip_gecmisi_: List[np.ndarray] = []
        self.dogruluk_gecmisi_: List[float] = []
        self.nicemleme_hatasi_gecmisi_: List[float] = []
        self.adim_kayitlari_: List[AdimKaydi] = []

    @staticmethod
    def oklid_mesafeleri(x: np.ndarray, prototipler: np.ndarray) -> np.ndarray:
        """
        Gelen x vektörünün tüm prototiplere olan Öklid mesafesini hesaplar:
            d(x, W_j) = sqrt( sum_k (x_k - W_jk)^2 )
        """
        fark = prototipler - x  # (M, D)
        return np.sqrt(np.sum(fark ** 2, axis=1))

    def _pencere_icinde_mi(self, d1: float, d2: float) -> bool:
        """
        Kohonen'in LVQ2.1 / LVQ3 pencere (window) koşulu:
            min(d1/d2, d2/d1) > s,   burada s = (1 - w) / (1 + w)
        Veri, iki rakip prototipin karar sınırına yeterince yakınsa True döner.
        """
        if d1 == 0.0 or d2 == 0.0:
            return False
        s = (1.0 - self.pencere) / (1.0 + self.pencere)
        oran = min(d1 / d2, d2 / d1)
        return oran > s

    def _prototipleri_baslat(
        self,
        X: np.ndarray,
        y: np.ndarray,
        baslangic_prototipleri: Optional[np.ndarray] = None,
        baslangic_etiketleri: Optional[np.ndarray] = None,
    ) -> None:
        """
        Prototipleri akıllıca başlatır: her sınıfın kendi örneklerinden rastgele seçer.
        (Tamamen rastgele noktalardan çok daha hızlı ve kararlı yakınsar!)
        """
        self.siniflar_ = np.unique(y)
        if baslangic_prototipleri is not None and baslangic_etiketleri is not None:
            self.prototipler_ = np.array(baslangic_prototipleri, dtype=float, copy=True)
            self.prototip_etiketleri_ = np.array(baslangic_etiketleri, dtype=int, copy=True)
            return

        rng = np.random.default_rng(self.rastgele_tohum)
        p_list, e_list = [], []
        for sinif in self.siniflar_:
            sinif_verileri = X[y == sinif]
            secim_sayisi = min(self.sinif_basi_prototip, len(sinif_verileri))
            indeksler = rng.choice(len(sinif_verileri), size=secim_sayisi, replace=False)
            for idx in indeksler:
                p_list.append(sinif_verileri[idx].copy())
                e_list.append(int(sinif))
        self.prototipler_ = np.vstack(p_list)
        self.prototip_etiketleri_ = np.array(e_list, dtype=int)

    def egit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        baslangic_prototipleri: Optional[np.ndarray] = None,
        baslangic_etiketleri: Optional[np.ndarray] = None,
        karistir: bool = True,
        adim_kaydet: bool = False,
    ) -> "LVQSiniflandirici":
        """LVQ modelini verilen etiketli eğitim verisi üzerinde eğitir."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        self._prototipleri_baslat(X, y, baslangic_prototipleri, baslangic_etiketleri)
        assert self.prototipler_ is not None and self.prototip_etiketleri_ is not None

        self.prototip_gecmisi_ = [self.prototipler_.copy()]
        self.dogruluk_gecmisi_ = [self.dogruluk(X, y)]
        self.nicemleme_hatasi_gecmisi_ = [self.nicemleme_hatasi(X)]
        self.adim_kayitlari_ = []

        rng = np.random.default_rng(self.rastgele_tohum)
        n_ornek = len(X)
        adim_sayaci = 0

        for tur in range(1, self.tur_sayisi + 1):
            # Öğrenme oranı α zamanla küçülür: başta hızlı keşif -> sonda ince ayar
            if self.alpha_azalt and self.tur_sayisi > 1:
                alpha = self.ogrenme_orani * (1.0 - (tur - 1) / self.tur_sayisi)
                alpha = max(alpha, self.ogrenme_orani * 0.05)
            else:
                alpha = self.ogrenme_orani

            sira = rng.permutation(n_ornek) if karistir else np.arange(n_ornek)

            for idx in sira:
                adim_sayaci += 1
                x = X[idx]
                gercek = int(y[idx])

                # 1) Tüm prototiplere Öklid mesafesini hesapla
                mesafeler = self.oklid_mesafeleri(x, self.prototipler_)
                sirali = np.argsort(mesafeler)
                c1 = int(sirali[0])  # Kazanan (en yakın) prototip
                c1_etiket = int(self.prototip_etiketleri_[c1])
                eski_p1 = self.prototipler_[c1].copy()

                ikinci_idx: Optional[int] = None
                eski_p2: Optional[np.ndarray] = None
                yeni_p2: Optional[np.ndarray] = None
                dogru_mu = c1_etiket == gercek
                islem = "GUNCELLEME YOK"

                if self.varyant == "LVQ1" or len(self.prototipler_) < 2:
                    # --- LVQ1 ALTIN KURALI ---
                    if dogru_mu:
                        # Doğru tahmin -> Kazananı veriye doğru ÇEK (+α)
                        self.prototipler_[c1] = self.prototipler_[c1] + alpha * (x - self.prototipler_[c1])
                        islem = "CEK (+α)"
                    else:
                        # Yanlış tahmin -> Kazananı veriden uzağa İT (-α)
                        self.prototipler_[c1] = self.prototipler_[c1] - alpha * (x - self.prototipler_[c1])
                        islem = "IT (-α)"
                else:
                    # Kohonen'in önerisi: İlk %30 turda LVQ1 ile prototipleri doğru bölgelere
                    # oturt, ardından LVQ2.1/LVQ3 ile karar sınırını hassas biçimde keskinleştir!
                    isinma_tur = max(3, int(self.tur_sayisi * 0.30))
                    if tur <= isinma_tur:
                        if dogru_mu:
                            self.prototipler_[c1] += alpha * (x - self.prototipler_[c1])
                            islem = "ISINMA CEK (+α)"
                        else:
                            self.prototipler_[c1] -= alpha * (x - self.prototipler_[c1])
                            islem = "ISINMA IT (-α)"
                    else:
                        # --- LVQ2.1 ve LVQ3 İnce Ayar Aşaması (En yakın 2 prototipe bak) ---
                        c2 = int(sirali[1])
                        c2_etiket = int(self.prototip_etiketleri_[c2])
                        d1, d2 = float(mesafeler[c1]), float(mesafeler[c2])
                        pencere_ici = self._pencere_icinde_mi(d1, d2)
                        ince_alpha = alpha * 0.45

                        if pencere_ici and (c1_etiket != c2_etiket) and (c1_etiket == gercek or c2_etiket == gercek):
                            # Biri doğru biri yanlış sınıfta VE veri pencere içinde -> İKİSİNİ BİRDEN GÜNCELLE!
                            ikinci_idx = c2
                            eski_p2 = self.prototipler_[c2].copy()
                            if c1_etiket == gercek:
                                self.prototipler_[c1] += ince_alpha * (x - self.prototipler_[c1])
                                self.prototipler_[c2] -= ince_alpha * (x - self.prototipler_[c2])
                            else:
                                self.prototipler_[c1] -= ince_alpha * (x - self.prototipler_[c1])
                                self.prototipler_[c2] += ince_alpha * (x - self.prototipler_[c2])
                            yeni_p2 = self.prototipler_[c2].copy()
                            islem = f"{self.varyant} CIFT (Pencere)"
                        elif self.varyant == "LVQ3" and pencere_ici and (c1_etiket == gercek and c2_etiket == gercek):
                            # LVQ3 denge kuralı: ikisi de doğru sınıftaysa ε·α ile nazikçe yaklaştır
                            ikinci_idx = c2
                            eski_p2 = self.prototipler_[c2].copy()
                            self.prototipler_[c1] += (self.epsilon * ince_alpha) * (x - self.prototipler_[c1])
                            self.prototipler_[c2] += (self.epsilon * ince_alpha) * (x - self.prototipler_[c2])
                            yeni_p2 = self.prototipler_[c2].copy()
                            islem = "LVQ3 DENGE (+ε·α)"

                if adim_kaydet:
                    self.adim_kayitlari_.append(
                        AdimKaydi(
                            adim_no=adim_sayaci,
                            tur=tur,
                            x=x.copy(),
                            gercek_sinif=gercek,
                            kazanan_indeks=c1,
                            kazanan_sinif=c1_etiket,
                            mesafeler=mesafeler.copy(),
                            dogru_mu=dogru_mu,
                            islem=islem,
                            eski_prototip=eski_p1,
                            yeni_prototip=self.prototipler_[c1].copy(),
                            ikinci_indeks=ikinci_idx,
                            eski_ikinci=eski_p2,
                            yeni_ikinci=yeni_p2,
                            alpha=alpha,
                        )
                    )

            # Tur sonu metriklerini kaydet
            self.prototip_gecmisi_.append(self.prototipler_.copy())
            self.dogruluk_gecmisi_.append(self.dogruluk(X, y))
            self.nicemleme_hatasi_gecmisi_.append(self.nicemleme_hatasi(X))

        return self

    def tahmin_et(self, X: np.ndarray) -> np.ndarray:
        """
        TEST AŞAMASI: Prototipler artık sabittir!
        Her yeni veri için en yakın prototipi bulur ve onun sınıfını döndürür.
        """
        if self.prototipler_ is None or self.prototip_etiketleri_ is None:
            raise RuntimeError("Model henüz eğitilmedi! Önce egit() metodunu çağırın.")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        # Vektörleştirilmiş Öklid mesafe matrisi: (N, M)
        fark = X[:, np.newaxis, :] - self.prototipler_[np.newaxis, :, :]
        mesafeler = np.sqrt(np.sum(fark ** 2, axis=2))
        kazananlar = np.argmin(mesafeler, axis=1)
        return self.prototip_etiketleri_[kazananlar]

    def dogruluk(self, X: np.ndarray, y: np.ndarray) -> float:
        tahminler = self.tahmin_et(X)
        return float(np.mean(tahminler == np.asarray(y, dtype=int)))

    def nicemleme_hatasi(self, X: np.ndarray) -> float:
        """Her verinin en yakın prototipine olan ortalama Öklid uzaklığı."""
        assert self.prototipler_ is not None
        X = np.asarray(X, dtype=float)
        fark = X[:, np.newaxis, :] - self.prototipler_[np.newaxis, :, :]
        mesafeler = np.sqrt(np.sum(fark ** 2, axis=2))
        return float(np.mean(np.min(mesafeler, axis=1)))


# =============================================================================
# 4. KIYASLAMA İÇİN TEMEL k-NN SINIFLANDIRICI
# =============================================================================

class BasitKNN:
    """LVQ ile bellek ve tahmin hızını kıyaslamak için sıfırdan k-NN."""

    def __init__(self, k: int = 3) -> None:
        self.k = k
        self.X_egitim_: Optional[np.ndarray] = None
        self.y_egitim_: Optional[np.ndarray] = None

    def egit(self, X: np.ndarray, y: np.ndarray) -> "BasitKNN":
        # k-NN eğitim yapmaz, TÜM veriyi hafızada saklar!
        self.X_egitim_ = np.asarray(X, dtype=float).copy()
        self.y_egitim_ = np.asarray(y, dtype=int).copy()
        return self

    def tahmin_et(self, X: np.ndarray) -> np.ndarray:
        assert self.X_egitim_ is not None and self.y_egitim_ is not None
        X = np.asarray(X, dtype=float)
        fark = X[:, np.newaxis, :] - self.X_egitim_[np.newaxis, :, :]
        mesafeler = np.sqrt(np.sum(fark ** 2, axis=2))
        komsu_indeks = np.argsort(mesafeler, axis=1)[:, : self.k]
        komsu_etiket = self.y_egitim_[komsu_indeks]
        tahminler = []
        for satir in komsu_etiket:
            degerler, sayilar = np.unique(satir, return_counts=True)
            tahminler.append(int(degerler[np.argmax(sayilar)]))
        return np.array(tahminler, dtype=int)


# =============================================================================
# 5. DEĞERLENDİRME METRİKLERİ & TABAKALI BÖLME (STRATIFIED SPLIT)
# =============================================================================

def tabakali_bol(
    X: np.ndarray, y: np.ndarray, test_orani: float = 0.25, tohum: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Her sınıfın oranını koruyarak veriyi Eğitim ve Test olarak böler."""
    rng = np.random.default_rng(tohum)
    egitim_idx, test_idx = [], []
    for sinif in np.unique(y):
        idx = np.where(y == sinif)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_orani)))
        test_idx.extend(idx[:n_test])
        egitim_idx.extend(idx[n_test:])
    egitim_idx = np.array(egitim_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(egitim_idx)
    rng.shuffle(test_idx)
    return X[egitim_idx], X[test_idx], y[egitim_idx], y[test_idx]


def metrik_hesapla(y_gercek: np.ndarray, y_tahmin: np.ndarray) -> Dict[str, object]:
    """Doğruluk, Makro F1-Skoru ve Karışıklık Matrisi (Confusion Matrix) hesaplar."""
    y_gercek = np.asarray(y_gercek, dtype=int)
    y_tahmin = np.asarray(y_tahmin, dtype=int)
    siniflar = np.unique(np.concatenate([y_gercek, y_tahmin]))
    n_sinif = len(siniflar)
    sinif_to_i = {int(s): i for i, s in enumerate(siniflar)}

    cm = np.zeros((n_sinif, n_sinif), dtype=int)
    for g, t in zip(y_gercek, y_tahmin):
        cm[sinif_to_i[int(g)], sinif_to_i[int(t)]] += 1

    f1_list = []
    for i in range(n_sinif):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        kesinlik = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        duyarlilik = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * kesinlik * duyarlilik / (kesinlik + duyarlilik)) if (kesinlik + duyarlilik) > 0 else 0.0
        f1_list.append(f1)

    return {
        "dogruluk": float(np.mean(y_gercek == y_tahmin)),
        "makro_f1": float(np.mean(f1_list)),
        "karisiklik_matrisi": cm,
        "siniflar": siniflar,
    }


def tahmin_suresi_olc(model, X_test: np.ndarray, tekrar: int = 200) -> float:
    """Ortalama tek seferlik toplu tahmin süresini milisaniye (ms) olarak ölçer."""
    t0 = time.perf_counter()
    for _ in range(tekrar):
        model.tahmin_et(X_test)
    t1 = time.perf_counter()
    return ((t1 - t0) / tekrar) * 1000.0
