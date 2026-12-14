# BMM4111 Makine Öğrenmesi — Dönem Ödevi

**Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme**

Öğrenci: Özge Aydın — 202313709025
Balıkesir Üniversitesi, Bilgisayar Mühendisliği Bölümü

## Veri kümesi
**Inside Airbnb — İstanbul ilanları** (`listings.csv.gz`, detaylı sürüm)
Snapshot tarihi: **25 Eylül 2026** · Kaynak: https://insideairbnb.com/get-the-data/ · Lisans: Creative Commons

27.232 ilan, 90 sütun. Veri boyutu nedeniyle depoya eklenmemiştir.

**Veriyi edinme:** Yukarıdaki sayfada "Istanbul" bölümünden 25 Eylül 2026 tarihli
`listings.csv.gz` dosyasını indirip açmadan `data/` klasörüne koyun.

## Görevler
| Görev | Hedef | Modeller |
|---|---|---|
| Sınıflandırma | `room_type` (4 sınıf, dengesiz) | Baseline, Random Forest, Random Forest (balanced), ANN (MLP) |
| Regresyon | `log(price)` | Baseline, Ridge, Random Forest |
| Kümeleme | — (gözetimsiz) | K-Means (k = 6) |

Görevler arası ayrım: bir görevin hedefi diğer görevlerde özellik olarak kullanılmaz.
Sınıflandırmada fiyat ve türevleri, regresyonda `room_type`, kümelemede ikisi de kullanılmaz
(kümelemede yalnız sonuçları yorumlamak için kullanılır).

Sızıntı nedeniyle özellik olarak kullanılmayanlar: fiyattan türetilen sütunlar
(`price_quote_*`, `estimated_revenue_l365d`); sınıflandırmada `property_type` ve oda tipine
göre ev sahibi ilan sayıları (bkz. `06_sizinti.py`).

## Kurulum
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma sırası
Betikler `src/` klasöründen, proje kök klasörü çalışma dizini olacak şekilde çalıştırılır:

| Sıra | Dosya | Açıklama |
|---|---|---|
| 1 | `src/01_veri_tanima.py` | Ham veri: boyut, eksik değerler, kirli sütun örnekleri |
| 2 | `src/temizlik.py` | Temizlik kuralları ve kontrolleri (diğer betikler bu dosyayı kullanır) |
| 3 | `src/02_grafikler.py` | Veri tanıma grafikleri (eksik değerler, fiyat dağılımı, sınıflar, ilçeler) |
| 4 | `src/03_siniflandirma.py` | Sınıflandırma: CV ile model seçimi, test, karmaşıklık matrisleri |
| 5 | `src/04_regresyon.py` | Regresyon: CV ile model seçimi, gerçek-tahmin grafiği |
| 6 | `src/05_kumeleme.py` | K-Means, dirsek ve silhouette ile k seçimi, küme profilleri |
| 7 | `src/06_sizinti.py` | Sızıntı deneyleri: türetilmiş sütunlar, ev sahibine göre bölme |

Ortak ayarlar: `src/config.py` (seed, yollar), `src/ortak.py` (özellik listeleri, ön işleme).
Grafikler `figures/`, betik çıktıları `notlar/` klasöründedir.

## Ön işleme özeti
- **Satır bazlı, veriden öğrenmeyen temizlik** (`temizlik.py`): metin → sayı (fiyat, banyo),
  yeni özellikler (olanak sayısı, ev sahibi kıdemi, yorum yok göstergesi), sabit eşiklerle kırpma,
  lisans kategorileri, fiyat aralığı 300–100.000 TL.
- **Veriden öğrenen adımlar `Pipeline` içinde** (`ortak.py`): medyan / en sık değerle doldurma,
  ölçekleme, one-hot kodlama. Yalnız eğitim verisinden fit edilir.

## Yeniden üretilebilirlik
- Tüm rastgelelik `RANDOM_STATE = 42` ile sabitlenmiştir (bölme, CV, modeller, K-Means).
- Paket sürümleri `requirements.txt` dosyasındadır.