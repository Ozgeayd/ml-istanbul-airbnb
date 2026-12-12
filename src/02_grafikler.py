import numpy as np
import matplotlib.pyplot as plt
from config import FIG_DIR
from temizlik import yukle_ham, temizle, FIYAT_ALT, FIYAT_UST

FIG_DIR.mkdir(exist_ok=True)
ham = yukle_ham()
df = temizle(ham)

# 1) Sütunlara göre eksik değer oranı
e = (100 * ham.isna().mean()).sort_values(ascending=False)
e = e[e > 0]
plt.figure(figsize=(8, 8))
e.plot(kind="barh")
plt.gca().invert_yaxis()
plt.xlabel("% eksik"); plt.title("Sütunlara göre eksik değer oranı (ham veri)")
plt.tight_layout(); plt.savefig(FIG_DIR / "01_eksik_degerler.png"); plt.close()

# 2) Fiyat: ham dağılım ve log dönüşümü
p = df["price"].dropna()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(p.clip(upper=50_000), bins=80)
ax[0].set_title("Gecelik fiyat (TL) — gösterim 50.000'de kırpıldı"); ax[0].set_xlabel("TL")
ax[1].hist(np.log(p[p.between(FIYAT_ALT, FIYAT_UST)]), bins=80)
ax[1].set_title(f"log(fiyat), {FIYAT_ALT}–{FIYAT_UST:,} TL arası"); ax[1].set_xlabel("log(TL)")
plt.tight_layout(); plt.savefig(FIG_DIR / "02_fiyat_dagilimi.png"); plt.close()

# 3) Sınıf dağılımı
df["room_type"].value_counts().plot(kind="bar", rot=15, title="room_type dağılımı")
plt.ylabel("ilan sayısı")
plt.tight_layout(); plt.savefig(FIG_DIR / "03_sinif_dagilimi.png"); plt.close()

# 4) İlçeye göre medyan fiyat (en çok ilanı olan 12 ilçe)
ilce = df["neighbourhood_cleansed"].value_counts().head(12).index
df[df["neighbourhood_cleansed"].isin(ilce)].groupby("neighbourhood_cleansed")["price"] \
    .median().sort_values().plot(kind="barh", title="İlçeye göre medyan gecelik fiyat (TL)")
plt.xlabel("TL")
plt.tight_layout(); plt.savefig(FIG_DIR / "04_ilce_fiyat.png"); plt.close()

print("Grafikler kaydedildi:", FIG_DIR)