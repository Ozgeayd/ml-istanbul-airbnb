import json
import numpy as np
import pandas as pd
from config import DATA_PATH


def yukle_ham():
    return pd.read_csv(DATA_PATH)


def _olanak_say(s):
    try:
        return len(json.loads(s))
    except (TypeError, ValueError):
        return np.nan


def temizle(df):
    """Veriden hiçbir şey ÖĞRENMEYEN, satır bazlı deterministik temizlik.
    (Ortalama/medyan gibi veriden öğrenilen işlemler pipeline içinde yapılacak.)"""
    df = df.copy()

    # 1) Tamamen boş sütunlar
    df = df.dropna(axis=1, how="all")

    # 2) Fiyat: "$1,234.50" -> 1234.50 (TL)
    df["price"] = df["price"].str.replace(r"[$,]", "", regex=True).astype(float)

    # 3) Banyo metni -> sayı + paylaşımlı mı
    t = df["bathrooms_text"].str.lower()
    df["banyo_sayisi"] = t.str.extract(r"(\d+\.?\d*)")[0].astype(float)
    yarim = t.str.contains("half", na=False) & df["banyo_sayisi"].isna()
    df.loc[yarim, "banyo_sayisi"] = 0.5
    df["banyo_paylasimli"] = t.str.contains("shared", na=False).astype(int)

    # 4) Olanak (amenities) sayısı
    df["olanak_sayisi"] = df["amenities"].apply(_olanak_say)

    # 5) Ev sahibi kıdemi (ay)
    df["ev_sahibi_kidem_ay"] = df["hosts_time_as_host_years"] * 12 + df["hosts_time_as_host_months"]

    # 6) t/f -> 1/0
    df["superhost"] = (df["host_is_superhost"] == "t").astype(int)

    # 7) Yapısal eksiklik: yorum yoksa aylık yorum mantıken 0'dır
    df["yorum_yok"] = (df["number_of_reviews"] == 0).astype(int)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

    # 8) Ölçek dışı puan (0, ama ölçek 1-5) -> eksik say
    df.loc[df["review_scores_rating"] == 0, "review_scores_rating"] = np.nan

    # 9) Aşırı değerleri alan bilgisiyle sınırla (sabit eşik, veriden öğrenilmiyor)
    df["bedrooms"] = df["bedrooms"].clip(upper=10)
    df["beds"] = df["beds"].clip(upper=20)
    df["minimum_nights"] = df["minimum_nights"].clip(upper=365)

    # 10) Lisans metni -> kategori ("12-3456" sahte yer tutucu)
    lic = df["license"].astype(str)
    df["lisans_durumu"] = np.select(
        [df["license"].isna(), lic.eq("Exempt"),
         lic.eq("Non-real estate listing"), lic.eq("12-3456")],
        ["yok", "muaf", "gayrimenkul_degil", "gecersiz"], default="numarali")
    return df


FIYAT_ALT, FIYAT_UST = 300, 100_000   # gecelik TL, alan bilgisine dayalı sabit sınırlar


def regresyon_satirlari(df):
    """Regresyon için: fiyatı olan ve makul aralıktaki ilanlar."""
    return df[df["price"].between(FIYAT_ALT, FIYAT_UST)].copy()


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    ham = yukle_ham()
    df = temizle(ham)
    print("Temizlik sonrası boyut:", df.shape)

    print("\nFiyat (TL) yüzdelikleri:\n",
          df["price"].quantile([0, .01, .05, .25, .5, .75, .95, .99, .999, 1]).round(0))
    print("Fiyat > 100.000 TL:", (df["price"] > 100_000).sum(),
          "| Fiyat < 300 TL:", (df["price"] < 300).sum())

    print("\nFiyat eksik ilanlarda availability_365:\n",
          df.loc[df["price"].isna(), "availability_365"].describe().round(1))
    print("Fiyatı olan ilanlarda availability_365:\n",
          df.loc[df["price"].notna(), "availability_365"].describe().round(1))

    print("\nTutarsızlık kontrolleri (ham -> temizlenmiş):")
    print("  bedrooms > 10       :", (ham["bedrooms"] > 10).sum(), "->", (df["bedrooms"] > 10).sum())
    print("  beds > 20           :", (ham["beds"] > 20).sum(), "->", (df["beds"] > 20).sum())
    print("  minimum_nights > 365:", (ham["minimum_nights"] > 365).sum(), "->", (df["minimum_nights"] > 365).sum())
    print("  puanı 0 olan        :", (ham["review_scores_rating"] == 0).sum(), "->", (df["review_scores_rating"] == 0).sum())
    print("  banyo_sayisi eksik  :", df["banyo_sayisi"].isna().sum())

    # property_type -> room_type sızıntısı: her property_type kaç farklı room_type'a karşılık geliyor?
    eslesme = (pd.crosstab(df["property_type"], df["room_type"]) > 0).sum(axis=1)
    print("\nproperty_type başına farklı room_type sayısı:\n", eslesme.value_counts())

    print("\nOlanak sayısı özeti:\n", df["olanak_sayisi"].describe().round(1))
    print("\nlisans_durumu:\n", df["lisans_durumu"].value_counts())

    reg = regresyon_satirlari(df)
    print("\nRegresyon satır sayısı:", len(reg), "/", len(df),
          f"(çıkan: fiyat eksik {df['price'].isna().sum()}, aralık dışı {df['price'].notna().sum() - len(reg)})")