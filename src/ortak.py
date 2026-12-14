import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from temizlik import yukle_ham, temizle, regresyon_satirlari

TARGET_CLF = "room_type"
TARGET_REG = "log_fiyat"

# Her iki görevde de kullanılan özellikler
# (fiyat ve türevleri, room_type, property_type, oda tipine göre ev sahibi sayıları YOK)
ORTAK_SAYISAL = [
    "accommodates", "bedrooms", "beds", "banyo_sayisi", "banyo_paylasimli",
    "olanak_sayisi", "latitude", "longitude", "minimum_nights", "availability_365",
    "number_of_reviews", "reviews_per_month", "review_scores_rating",
    "review_scores_location", "review_scores_value", "yorum_yok",
    "ev_sahibi_kidem_ay", "calculated_host_listings_count", "superhost",
]
ORTAK_KATEGORIK = ["neighbourhood_cleansed", "lisans_durumu"]

# Sınıflandırma: hedef room_type -> ortak özellikler (fiyat yok)
CLF_SAYISAL, CLF_KATEGORIK = ORTAK_SAYISAL, ORTAK_KATEGORIK
# Regresyon: hedef fiyat -> ortak özellikler (room_type, sınıflandırma hedefi olduğu için yok)
REG_SAYISAL, REG_KATEGORIK = ORTAK_SAYISAL, ORTAK_KATEGORIK


def veri():
    return temizle(yukle_ham())


def regresyon_verisi():
    df = regresyon_satirlari(veri())
    df["log_fiyat"] = np.log(df["price"])   # çarpık fiyat -> log ölçek
    return df


def on_isleme(sayisal, kategorik):
    """Tanımlanır ama fit edilmez; fit pipeline içinde yalnız eğitim verisiyle yapılır."""
    sayisal_pipe = Pipeline([
        ("doldur", SimpleImputer(strategy="median")),     # eğitimin medyanı
        ("olcekle", StandardScaler())])
    kategorik_pipe = Pipeline([
        ("doldur", SimpleImputer(strategy="most_frequent")),
        ("kodla", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20))])
    return ColumnTransformer([
        ("sayisal", sayisal_pipe, sayisal),
        ("kategorik", kategorik_pipe, kategorik)])