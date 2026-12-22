# 🧠 Öğrenen Vektör Nicemleme (LVQ) — İnteraktif Görsel Laboratuvar & Sıfırdan Python Uygulaması

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Canl%C4%B1%20Uygulama-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NumPy](https://img.shields.io/badge/Algoritma-Saf%20NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/Lisans-MIT-10B981.svg)](LICENSE)

**Öğrenen Vektör Nicemleme (Learning Vector Quantization — LVQ)** algoritmasının iç yapısını hiçbir hazır LVQ kütüphanesi kullanmadan, **tamamen sıfırdan saf NumPy ile** anlatan ve **Streamlit** üzerinden etkileşimli olarak görselleştiren eğitim & demo projesi.

---

## ✨ Neler Var?

### 1. İnteraktif Streamlit Web Uygulaması (`app.py`)
- **🎮 Adım Adım LVQ Simülatörü:** Tek tek örneklerle (`⏭ 1 Örnek İlerle`) Öklid mesafelerini, kazanan prototipi, **Çek (`+α`) / İt (`−α`)** oklarını, prototip yürüyüş izlerini ve canlı formül hesabını inceleyin.
- **⚖️ LVQ1 · LVQ2.1 · LVQ3 Kıyaslaması:** Aynı tabakalı eğitim/test bölünmesi üzerinde üç algoritmanın Voronoi karar sınırlarını, sınır **Pencere (Window)** bandını ve metriklerini yan yana görün.
- **🌸 Gerçek Veri (Fisher Iris) & k-NN Kıyaslaması:** 3 sınıflı, 4 özellikli gerçek Iris veri setinde normalizasyonun etkisini, Karışıklık Matrisini, k-NN ile hız/bellek farkını inceleyin ve kendi çiçek ölçülerinizi girerek canlı tahmin alın.
- **📚 Sıfırdan LVQ Rehberi:** Vektör, nicemleme, okul bahçesi analojisi ve temel formüllerin 1 dakikalık özeti.

### 2. Sıfırdan Modüler Python Çekirdeği & 5 Analiz Deneyi
- **`LVQSiniflandirici` (`lvq_algoritma.py`):** LVQ1, LVQ2.1 (pencere kuralı), LVQ3 (epsilon denge kuralı), doğrusal `α` azaltma (decay) ve adım adım iz kaydı.
- **Veri Sızıntısız Ön İşleme (`MinMaxOlcekleyici`):** Ölçekleme yalnızca eğitim verisine `fit` edilir; test verisine `transform` uygulanır.
- **Doğrulanan Birim Testleri (`test_lvq.py`):** El hesabı örneği, normalizasyon, Iris doğruluk eşiği ve doğrusal olmayan İki Ay verisi için otomatik testler.

---

## 📊 Örnek Deney Sonuçları

| Deney | Öne Çıkan Sonuç |
|---|---|
| **1. El Hesabı Doğrulaması (`α = 0.2`)** | `W₁: (6.00, 6.00)` → Çek: **`(6.40, 6.20)`** → İt: **`(6.68, 6.44)`** · Test `(3.0, 4.5)` → **Limon** |
| **2. Voronoi & Prototip Yürüyüşü** | Ters yerleştirilmiş başlangıç (`%1.9`) → 25 tur sonunda **`%98.1`** doğruluk |
| **3. LVQ1 vs LVQ2.1 vs LVQ3** | Aynı test setinde **`%98.5` / `%98.5` / `%97.0`** doğruluk |
| **4. Doğrusal Olmayan İki Ay (Two Moons)** | Sınıf başına 1 prototip (**`%71.8`**) → 4 prototip (**`%98.7`**) |
| **5. Gerçek Fisher Iris (Normalizasyon & k-NN)** | Ölçeklemesiz **`%80.6`** → Normalize **`%91.7`** (Makro F1: `0.917`) · k-NN'nin sadece **`%7.9`** belleğiyle (**9 prototip** vs 114 ham veri) **~31x daha hızlı** tahmin! |

### Üretilen Görsellerden Örnekler

<p align="center">
  <img src="ciktilar/02_voronoi_evrimi.png" alt="Voronoi Evrimi ve Prototip Yürüyüşü" width="100%"/>
</p>

<p align="center">
  <img src="ciktilar/04_coklu_prototip_aylar.png" alt="Çoklu Prototipin Doğrusal Olmayan Verideki Gücü" width="100%"/>
</p>

<p align="center">
  <img src="ciktilar/05_iris_normalizasyon_ve_knn_kiyas.png" alt="Fisher Iris Normalizasyon ve k-NN Kıyaslaması" width="100%"/>
</p>

---

## 📁 Proje Dosya Yapısı

```text
lvq_proje/
├── app.py                  # Streamlit web uygulaması (canlıya alma giriş dosyası)
├── lvq_algoritma.py        # Sıfırdan LVQ1, LVQ2.1, LVQ3, MinMaxOlcekleyici, BasitKNN, Metrikler
├── veri_setleri.py         # Elma-Limon, 3 Sınıflı Küme, İki Ay, Sunum El Hesabı, Fisher Iris
├── gorsellestirme.py       # 5 adet yüksek çözünürlüklü Matplotlib grafik üreticisi
├── main.py                 # 5 deneyi terminalde çalıştırıp ciktilar/ grafiklerini üreten script
├── test_lvq.py             # Birim testleri (unittest)
├── requirements.txt        # Python & Streamlit Cloud bağımlılıkları
├── .streamlit/
│   └── config.toml         # Streamlit tema ve sunucu ayarları
├── .gitignore              # GitHub için temiz yoksayma kuralları
├── LICENSE                 # MIT Lisansı
└── ciktilar/               # Analiz grafikleri (PNG)
```

---

## 💻 Yerelde Çalıştırma

```bash
# 1. Repoyu klonla
git clone https://github.com/<KULLANICI_ADIN>/<REPO_ADIN>.git
cd <REPO_ADIN>

# 2. Sanal ortam oluştur ve bağımlılıkları kur
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 3. Streamlit web uygulamasını başlat
streamlit run app.py
```

İsteğe bağlı olarak CLI deneylerini ve birim testlerini çalıştırmak için:

```bash
python test_lvq.py
python main.py
```

---

## ☁️ Streamlit Community Cloud ile Ücretsiz Canlıya Alma

1. Bu klasörün içeriğini GitHub'da yeni bir depoya (repository) yükleyin:
   ```bash
   git init
   git add .
   git commit -m "LVQ interaktif Streamlit uygulamasi"
   git branch -M main
   git remote add origin https://github.com/<KULLANICI_ADIN>/<REPO_ADIN>.git
   git push -u origin main
   ```
2. [share.streamlit.io](https://share.streamlit.io/) adresine GitHub hesabınızla giriş yapın.
3. **"Create app"** → **"Deploy a public app from GitHub"** seçin.
4. Ayarları şu şekilde seçin ve **"Deploy!"** butonuna basın:
   - **Repository:** `<KULLANICI_ADIN>/<REPO_ADIN>`
   - **Branch:** `main`
   - **Main file path:** `app.py`

Streamlit Cloud `requirements.txt` ve `.streamlit/config.toml` dosyalarını otomatik algılayarak uygulamayı birkaç dakika içinde canlıya alacaktır!

---

## 📖 Kaynakça

- Teuvo Kohonen (1986), *"Learning Vector Quantization for Pattern Recognition"*, Helsinki University of Technology.
- Teuvo Kohonen (2001), *Self-Organizing Maps* (3rd ed.), Springer.

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
