"""
main.py
=======
Öğrenen Vektör Nicemleme (LVQ) — Sıfırdan Kapsamlı Uygulama ve Analiz Projesi.

Bu script 5 eğitici deneyi adım adım çalıştırır, her aşamayı anlaşılır Türkçe
tablolarla terminale yazdırır ve tüm yüksek çözünürlüklü grafikleri 'ciktilar/'
klasörüne kaydeder:

  DENEY 1: Sunumdaki Elma-Limon 2 Adımlı El Hesabının Birebir Doğrulaması
  DENEY 2: 160 Meyvelik Veri Setinde Voronoi Sınırının & Prototiplerin Evrimi
  DENEY 3: LVQ1 vs LVQ2.1 vs LVQ3 Karşılaştırması (Aynı Veri Bölünmesi)
  DENEY 4: Doğrusal Olmayan (İki Ay) Veride 2 Prototip vs 8 Prototip Gücü
  DENEY 5: Gerçek Fisher Iris (3 Sınıf, 4 Özellik) — Normalizasyon Etkisi,
           Karışıklık Matrisi, Makro F1 ve LVQ vs k-NN Hız/Bellek Kıyaslaması
"""

from __future__ import annotations
import os
import sys
import numpy as np

# Windows terminalinde Türkçe karakterler ve emojiler için UTF-8 ayarı
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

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
)
from gorsellestirme import (
    grafik_adim_adim_cek_it,
    grafik_coklu_prototip_aylar,
    grafik_iris_analizi,
    grafik_varyant_karsilastirma,
    grafik_voronoi_evrimi,
)


CIKTI_KLASORU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")


def baslik_yaz(metin: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {metin}")
    print("=" * 78)


def _nokta(v: np.ndarray) -> str:
    return f"({float(v[0]):.2f}, {float(v[1]):.2f})"


def deney_1_adim_adim_sunum_ornegi() -> None:
    baslik_yaz("DENEY 1: SUNUMDAKİ 2 ADIMLI ELMA-LİMON ÖRNEĞİ (ADIM ADIM HESAP)")
    d = sunum_ornek_verisi()
    siniflar = d["sinif_isimleri"]

    print(f"Başlangıç Prototipleri (α = {d['alpha']}):")
    print(f"  ★ W1 (Elma)  = {_nokta(d['baslangic_prototipleri'][0])}")
    print(f"  ★ W2 (Limon) = {_nokta(d['baslangic_prototipleri'][1])}")

    model = LVQSiniflandirici(
        sinif_basi_prototip=1,
        ogrenme_orani=d["alpha"],
        tur_sayisi=1,
        varyant="LVQ1",
        alpha_azalt=False,
    )
    model.egit(
        d["X_egitim"],
        d["y_egitim"],
        baslangic_prototipleri=d["baslangic_prototipleri"],
        baslangic_etiketleri=d["baslangic_etiketleri"],
        karistir=False,
        adim_kaydet=True,
    )

    for k in model.adim_kayitlari_:
        durum = "DOĞRU TAHMİN ✓ -> ÇEK (+α)" if k.dogru_mu else "YANLIŞ TAHMİN ✗ -> İT (−α)"
        print(f"\n--- Adım {k.adim_no}: Gelen Veri x = {_nokta(k.x)} | Gerçek Sınıf: {siniflar[k.gercek_sinif]} ---")
        print(f"  Öklid Mesafeleri -> d(x, W1) = {k.mesafeler[0]:.2f}  |  d(x, W2) = {k.mesafeler[1]:.2f}")
        print(f"  Kazanan Prototip -> W{k.kazanan_indeks + 1} ({siniflar[k.kazanan_sinif]})  ==>  {durum}")
        print(
            f"  Güncelleme       -> W{k.kazanan_indeks + 1}: "
            f"({k.eski_prototip[0]:.2f}, {k.eski_prototip[1]:.2f})  ==>  "
            f"({k.yeni_prototip[0]:.2f}, {k.yeni_prototip[1]:.2f})"
        )

    # Test aşaması
    x_test = d["X_test"]
    mesafe_test = LVQSiniflandirici.oklid_mesafeleri(x_test[0], model.prototipler_)
    tahmin = int(model.tahmin_et(x_test)[0])
    print(f"\n--- TEST AŞAMASI (Prototipler Sabit!): x_test = {_nokta(x_test[0])} ---")
    print(f"  d(x_test, W1) = {mesafe_test[0]:.2f}  |  d(x_test, W2) = {mesafe_test[1]:.2f}")
    print(f"  >>> LVQ Tahmini: {siniflar[tahmin].upper()}!")

    yol = os.path.join(CIKTI_KLASORU, "01_adim_adim_cek_it.png")
    grafik_adim_adim_cek_it(d["baslangic_prototipleri"], d["baslangic_etiketleri"], model.adim_kayitlari_, x_test, yol)
    print(f"  [Grafik kaydedildi]: {yol}")


def deney_2_voronoi_evrimi() -> None:
    baslik_yaz("DENEY 2: 160 MEYVELİK VERİ SETİNDE PROTOTİP YÜRÜYÜŞÜ VE VORONOİ EVRİMİ")
    X, y, siniflar, _ = elma_limon_seti(n_ornek=160, tohum=42)
    print(f"Veri kontrolü -> Toplam örnek: {len(X)} | Eksik/NaN değer: {int(np.isnan(X).sum())}")

    # Kasıtlı olarak kötü/ters bölgeden başlatarak LVQ'nun kendini nasıl düzelttiğini görelim!
    kotu_baslangic = np.array([[4.5, 4.5], [6.0, 5.5]])
    kotu_etiket = np.array([0, 1])

    model = LVQSiniflandirici(sinif_basi_prototip=1, ogrenme_orani=0.18, tur_sayisi=25, varyant="LVQ1", rastgele_tohum=42)
    model.egit(X, y, baslangic_prototipleri=kotu_baslangic, baslangic_etiketleri=kotu_etiket)

    print(f"  Başlangıç (Epoch 0) Doğruluğu : %{model.dogruluk_gecmisi_[0] * 100:.1f}  (Kasıtlı kötü başlangıç!)")
    print(f"  1. Tur Sonu (Epoch 1) Doğruluk: %{model.dogruluk_gecmisi_[1] * 100:.1f}")
    print(f"  5. Tur Sonu (Epoch 5) Doğruluk: %{model.dogruluk_gecmisi_[5] * 100:.1f}")
    print(f"  Final (Epoch 25) Doğruluk     : %{model.dogruluk_gecmisi_[-1] * 100:.1f}")
    print(f"  Öğrenilen Final Prototipler   : W1(Elma)={np.round(model.prototipler_[0], 2)}, W2(Limon)={np.round(model.prototipler_[1], 2)}")

    yol = os.path.join(CIKTI_KLASORU, "02_voronoi_evrimi.png")
    grafik_voronoi_evrimi(X, y, model, siniflar, yol)
    print(f"  [Grafik kaydedildi]: {yol}")


def deney_3_lvq_varyantlari() -> None:
    baslik_yaz("DENEY 3: LVQ1 vs LVQ2.1 vs LVQ3 KARŞILAŞTIRMASI (AYNI EĞİTİM/TEST BÖLÜNMESİ)")
    X, y, _, _ = elma_limon_seti(n_ornek=220, tohum=101)
    X_eg, X_te, y_eg, y_te = tabakali_bol(X, y, test_orani=0.30, tohum=42)

    modeller = {}
    for varyant in ("LVQ1", "LVQ2.1", "LVQ3"):
        m = LVQSiniflandirici(
            sinif_basi_prototip=2,
            ogrenme_orani=0.12,
            tur_sayisi=35,
            varyant=varyant,
            pencere=0.30,
            epsilon=0.15,
            rastgele_tohum=42,
        )
        m.egit(X_eg, y_eg)
        met = metrik_hesapla(y_te, m.tahmin_et(X_te))
        modeller[varyant] = m
        print(
            f"  {varyant:<6} -> Eğitim Doğruluğu: %{m.dogruluk(X_eg, y_eg)*100:5.1f} | "
            f"Test Doğruluğu: %{met['dogruluk']*100:5.1f} | Makro F1: {met['makro_f1']:.3f}"
        )

    yol = os.path.join(CIKTI_KLASORU, "03_lvq1_vs_lvq21_vs_lvq3.png")
    grafik_varyant_karsilastirma(X_eg, y_eg, X_te, y_te, modeller, yol)
    print(f"  [Grafik kaydedildi]: {yol}")


def deney_4_coklu_prototip_iki_ay() -> None:
    baslik_yaz("DENEY 4: DOĞRUSAL OLMAYAN (İKİ AY) VERİ SETİNDE ÇOKLU PROTOTİPİN GÜCÜ")
    X, y, _, _ = iki_ay_seti(n_ornek=260, gurultu=0.16, tohum=7)
    X_eg, X_te, y_eg, y_te = tabakali_bol(X, y, test_orani=0.30, tohum=42)

    m_az = LVQSiniflandirici(sinif_basi_prototip=1, ogrenme_orani=0.15, tur_sayisi=40, varyant="LVQ1", rastgele_tohum=42).egit(X_eg, y_eg)
    m_cok = LVQSiniflandirici(sinif_basi_prototip=4, ogrenme_orani=0.15, tur_sayisi=40, varyant="LVQ3", rastgele_tohum=42).egit(X_eg, y_eg)

    print(f"  Sınıf başına 1 prototip (Toplam 2 yıldız) -> Test Doğruluğu: %{m_az.dogruluk(X_te, y_te)*100:.1f}")
    print(f"  Sınıf başına 4 prototip (Toplam 8 yıldız) -> Test Doğruluğu: %{m_cok.dogruluk(X_te, y_te)*100:.1f}")
    print("  Yorum: Tek prototip düz çizgi çizer; çoklu prototip kavisli sınırları parça parça öğrenir!")

    yol = os.path.join(CIKTI_KLASORU, "04_coklu_prototip_aylar.png")
    grafik_coklu_prototip_aylar(X_te, y_te, m_az, m_cok, yol)
    print(f"  [Grafik kaydedildi]: {yol}")


def deney_5_gercek_iris_ve_knn_kiyas() -> None:
    baslik_yaz("DENEY 5: GERÇEK FISHER IRIS (3 SINIF, 4 ÖZELLİK) · NORMALİZASYON & k-NN KIYASI")
    X, y, siniflar, ozellikler = iris_veri_seti()
    print(f"Veri Seti Şeması -> {X.shape[0]} çiçek, {X.shape[1]} özellik, {len(siniflar)} sınıf | Eksik/NaN: {int(np.isnan(X).sum())}")

    # KRİTİK ML KURALI: Ölçeklemeden ÖNCE Eğitim/Test olarak böl (veri sızıntısını önle!)
    X_bozuk = olceksiz_tuzak_verisi(X)  # 1. özellik mikrometre (x1000)
    X_eg_ham, X_te_ham, y_eg, y_te = tabakali_bol(X_bozuk, y, test_orani=0.25, tohum=42)

    # A) Ölçekleme OLMADAN LVQ (Tuzak senaryosu!)
    lvq_olceksiz = LVQSiniflandirici(sinif_basi_prototip=3, ogrenme_orani=0.15, tur_sayisi=40, varyant="LVQ3", rastgele_tohum=42)
    lvq_olceksiz.egit(X_eg_ham, y_eg)
    met_olceksiz = metrik_hesapla(y_te, lvq_olceksiz.tahmin_et(X_te_ham))

    # B) YALNIZCA Eğitim verisiyle fit edilen Min-Max Normalizasyon SONRASI LVQ
    olcek = MinMaxOlcekleyici()
    X_eg = olcek.fit_transform(X_eg_ham)
    X_te = olcek.transform(X_te_ham)

    lvq_olcekli = LVQSiniflandirici(sinif_basi_prototip=3, ogrenme_orani=0.15, tur_sayisi=50, varyant="LVQ3", rastgele_tohum=42)
    lvq_olcekli.egit(X_eg, y_eg)
    y_tahmin_lvq = lvq_olcekli.tahmin_et(X_te)
    met_olcekli = metrik_hesapla(y_te, y_tahmin_lvq)

    # C) Aynı bölünmede k-NN (k=3) Baseline Kıyaslaması
    knn = BasitKNN(k=3).egit(X_eg, y_eg)
    met_knn = metrik_hesapla(y_te, knn.tahmin_et(X_te))

    lvq_ms = tahmin_suresi_olc(lvq_olcekli, X_te, tekrar=300)
    knn_ms = tahmin_suresi_olc(knn, X_te, tekrar=300)
    lvq_bellek = len(lvq_olcekli.prototipler_)
    knn_bellek = len(X_eg)

    print("\n  [1] Normalizasyon Etkisi (1. özellik µm, diğerleri cm iken):")
    print(f"      • Ölçeklemesiz LVQ3 : Test Doğruluğu = %{met_olceksiz['dogruluk']*100:5.1f}  (Büyük birim diğer 3 özelliği ezdi!)")
    print(f"      • Normalize LVQ3    : Test Doğruluğu = %{met_olcekli['dogruluk']*100:5.1f}  | Makro F1 = {met_olcekli['makro_f1']:.3f}")

    print("\n  [2] LVQ3 vs k-NN (k=3) Kıyaslaması (Aynı Normalize Veri):")
    print(f"      • LVQ3 -> Doğruluk: %{met_olcekli['dogruluk']*100:5.1f} | Hafıza: {lvq_bellek:3d} prototip | Tahmin Süresi: {lvq_ms:.3f} ms")
    print(f"      • k-NN -> Doğruluk: %{met_knn['dogruluk']*100:5.1f} | Hafıza: {knn_bellek:3d} ham veri | Tahmin Süresi: {knn_ms:.3f} ms")
    print(f"      >>> LVQ, k-NN'nin sadece %{(lvq_bellek/knn_bellek)*100:.1f} kadar belleğiyle {knn_ms/max(lvq_ms,1e-9):.1f}x daha hızlı tahmin yaptı!")

    print("\n  [3] Iris Test Karışıklık Matrisi (Satır=Gerçek, Sütun=Tahmin):")
    cm = met_olcekli["karisiklik_matrisi"]
    for ad, satir in zip(siniflar, cm):
        print(f"      {ad:<16}: {satir.tolist()}")

    yol = os.path.join(CIKTI_KLASORU, "05_iris_normalizasyon_ve_knn_kiyas.png")
    grafik_iris_analizi(
        met_olceksiz["dogruluk"],
        met_olcekli["dogruluk"],
        cm,
        siniflar,
        lvq_ms,
        knn_ms,
        lvq_bellek,
        knn_bellek,
        yol,
    )
    print(f"  [Grafik kaydedildi]: {yol}")


def main() -> None:
    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    print("\n" + "#" * 78)
    print("#  ÖĞRENEN VEKTÖR NİCEMLEME (LVQ) — SIFIRDAN DETAYLI PYTHON PROJESİ         #")
    print("#" * 78)

    deney_1_adim_adim_sunum_ornegi()
    deney_2_voronoi_evrimi()
    deney_3_lvq_varyantlari()
    deney_4_coklu_prototip_iki_ay()
    deney_5_gercek_iris_ve_knn_kiyas()

    print("\n" + "=" * 78)
    print(f"  TÜM DENEYLER BAŞARIYLA TAMAMLANDI! 5 grafik '{CIKTI_KLASORU}' içine kaydedildi.")
    print("  İnteraktif Streamlit uygulaması için: streamlit run app.py")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
