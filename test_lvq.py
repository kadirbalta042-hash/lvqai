"""
test_lvq.py
===========
Sıfırdan LVQ uygulamasının matematiksel doğruluğunu test eden birim testleri.
"""

import unittest
import numpy as np

from lvq_algoritma import LVQSiniflandirici, MinMaxOlcekleyici, tabakali_bol
from veri_setleri import iki_ay_seti, iris_veri_seti, sunum_ornek_verisi


class TestLVQMatematik(unittest.TestCase):
    def test_sunum_elma_limon_sayisal_ornek(self):
        """Sunumdaki 2 adımlık el hesabının birebir (6.4, 6.2) ve (6.68, 6.44) çıktığını doğrular."""
        d = sunum_ornek_verisi()
        model = LVQSiniflandirici(
            sinif_basi_prototip=1, ogrenme_orani=0.2, tur_sayisi=1, varyant="LVQ1", alpha_azalt=False
        )
        model.egit(
            d["X_egitim"],
            d["y_egitim"],
            baslangic_prototipleri=d["baslangic_prototipleri"],
            baslangic_etiketleri=d["baslangic_etiketleri"],
            karistir=False,
            adim_kaydet=True,
        )
        # Adım 1 (Çek): W1 = (6.4, 6.2)
        np.testing.assert_allclose(model.adim_kayitlari_[0].yeni_prototip, [6.4, 6.2], atol=1e-6)
        self.assertTrue(model.adim_kayitlari_[0].dogru_mu)
        # Adım 2 (İt): W1 = (6.68, 6.44)
        np.testing.assert_allclose(model.adim_kayitlari_[1].yeni_prototip, [6.68, 6.44], atol=1e-6)
        self.assertFalse(model.adim_kayitlari_[1].dogru_mu)
        # W2 değişmemiş olmalı
        np.testing.assert_allclose(model.prototipler_[1], [2.0, 4.0], atol=1e-6)
        # Test tahmini (3.0, 4.5) -> Limon (1)
        self.assertEqual(int(model.tahmin_et(d["X_test"])[0]), 1)

    def test_minmax_olcekleyici_sizintisiz(self):
        """MinMaxOlcekleyici'nin eğitim aralığına göre [0, 1] dönüştürdüğünü doğrular."""
        X_eg = np.array([[0.0, 100.0], [10.0, 200.0]])
        X_te = np.array([[5.0, 150.0]])
        sc = MinMaxOlcekleyici().fit(X_eg)
        np.testing.assert_allclose(sc.transform(X_te), [[0.5, 0.5]], atol=1e-8)

    def test_iris_yuksek_dogruluk_tum_varyantlar(self):
        """LVQ1, LVQ2.1 ve LVQ3'ün gerçek Iris veri setinde %90+ test doğruluğu verdiğini doğrular."""
        X, y, _, _ = iris_veri_seti()
        X_eg, X_te, y_eg, y_te = tabakali_bol(X, y, test_orani=0.25, tohum=42)
        sc = MinMaxOlcekleyici().fit(X_eg)
        X_eg_s, X_te_s = sc.transform(X_eg), sc.transform(X_te)

        for varyant in ("LVQ1", "LVQ2.1", "LVQ3"):
            m = LVQSiniflandirici(sinif_basi_prototip=3, ogrenme_orani=0.15, tur_sayisi=45, varyant=varyant, rastgele_tohum=42)
            m.egit(X_eg_s, y_eg)
            acc = m.dogruluk(X_te_s, y_te)
            self.assertGreaterEqual(acc, 0.90, f"{varyant} Iris doğruluğu beklenenden düşük: {acc:.2f}")

    def test_iki_ay_coklu_prototip_avantaji(self):
        """Doğrusal olmayan İki Ay verisinde çoklu prototipin tek prototipten belirgin iyi olduğunu doğrular."""
        X, y, _, _ = iki_ay_seti(n_ornek=220, gurultu=0.15, tohum=7)
        X_eg, X_te, y_eg, y_te = tabakali_bol(X, y, test_orani=0.30, tohum=42)
        m1 = LVQSiniflandirici(sinif_basi_prototip=1, ogrenme_orani=0.15, tur_sayisi=35, varyant="LVQ1", rastgele_tohum=42).egit(X_eg, y_eg)
        m4 = LVQSiniflandirici(sinif_basi_prototip=4, ogrenme_orani=0.15, tur_sayisi=35, varyant="LVQ3", rastgele_tohum=42).egit(X_eg, y_eg)
        self.assertGreater(m4.dogruluk(X_te, y_te), m1.dogruluk(X_te, y_te))


if __name__ == "__main__":
    unittest.main(verbosity=2)
