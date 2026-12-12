import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config import RANDOM_STATE, FIG_DIR
from ortak import veri

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
FIG_DIR.mkdir(exist_ok=True)

# k seçimi: silhouette k=6'da en yüksek (0.199), sonrasında belirgin düşüyor (k=7: 0.162);
# dirsek belirgin değil; 6 küme alan anlamıyla yorumlanabiliyor
K = 6

df = veri()

# --- Kümeleme özellikleri: hedefler (price, room_type, property_type) YOK ---
d = pd.DataFrame(index=df.index)
d["latitude"] = df["latitude"]
d["longitude"] = df["longitude"]
d["accommodates"] = df["accommodates"]
d["bedrooms"] = df["bedrooms"]
d["olanak_sayisi"] = df["olanak_sayisi"]
d["availability_365"] = df["availability_365"]
d["superhost"] = df["superhost"]
d["log_min_gece"] = np.log1p(df["minimum_nights"])                     # çarpık -> log
d["log_yorum"] = np.log1p(df["number_of_reviews"])
d["log_ev_sahibi_ilan"] = np.log1p(df["calculated_host_listings_count"])

# Uzaklık temelli -> ölçekleme şart
hazirla = Pipeline([("doldur", SimpleImputer(strategy="median")),
                    ("olcekle", StandardScaler())])
Xs = hazirla.fit_transform(d)

# --- k seçimi için dirsek + silhouette ---
ks = list(range(2, 11))
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(Xs, km.labels_, sample_size=5000, random_state=RANDOM_STATE))
    print(f"k={k:2d}  inertia={km.inertia_:10.0f}  silhouette={sil[-1]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Dirsek yöntemi"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(ks, sil, "o-"); ax[1].set_title("Silhouette skoru"); ax[1].set_xlabel("k")
ax[1].axvline(K, color="red", ls="--", lw=1)
plt.tight_layout(); plt.savefig(FIG_DIR / "kume_k_secimi.png"); plt.close()

print("\nKullanılan k:", K)
km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(Xs)
df["kume"] = km.labels_

# --- Yorumlama (fiyat ve room_type SADECE burada, kümeleri anlamak için) ---
profil = df.groupby("kume").agg(
    adet=("id", "size"),
    kisi=("accommodates", "mean"),
    yatak_odasi=("bedrooms", "mean"),
    olanak=("olanak_sayisi", "mean"),
    min_gece_medyan=("minimum_nights", "median"),
    musait_gun=("availability_365", "mean"),
    yorum_medyan=("number_of_reviews", "median"),
    ev_sahibi_ilan_medyan=("calculated_host_listings_count", "median"),
    superhost_orani=("superhost", "mean"),
    medyan_fiyat_TL=("price", "median"),
)
print("\nKüme profilleri:\n", profil.round(2))
print("\nKüme x oda tipi (satır = %100):\n",
      pd.crosstab(df["kume"], df["room_type"], normalize="index").round(2))
print("\nHer kümede en sık 3 ilçe:")
for k, g in df.groupby("kume"):
    print(f"  küme {k}:", g["neighbourhood_cleansed"].value_counts(normalize=True).head(3).round(2).to_dict())

# --- Harita: konuma göre kümeler ---
ornek = df.sample(8000, random_state=RANDOM_STATE)
plt.figure(figsize=(9, 6))
sc = plt.scatter(ornek["longitude"], ornek["latitude"], c=ornek["kume"], cmap="tab10", s=3, alpha=0.6)
plt.colorbar(sc, label="küme")
plt.xlabel("Boylam"); plt.ylabel("Enlem"); plt.title(f"İstanbul Airbnb ilanları — K-Means (k = {K})")
plt.tight_layout(); plt.savefig(FIG_DIR / "kume_harita.png"); plt.close()