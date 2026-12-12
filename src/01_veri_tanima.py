import pandas as pd
from config import DATA_PATH

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 120)

df = pd.read_csv(DATA_PATH)   # .gz dosyasını pandas doğrudan açar

print("Boyut:", df.shape)
print("\nTüm sütunlar:\n", df.columns.tolist())

# Eksik değerler: sayı ve yüzde, en çok eksik olandan aza
eksik = df.isna().sum()
eksik = pd.DataFrame({"eksik": eksik, "yuzde": (100 * eksik / len(df)).round(1)})
print("\nEksik değeri olan sütunlar:\n", eksik[eksik["eksik"] > 0].sort_values("yuzde", ascending=False))

print("\nTekrarlanan id:", df["id"].duplicated().sum())

# Kirli metin sütunlarından örnekler
for c in ["price", "host_response_rate", "host_acceptance_rate", "bathrooms_text",
          "host_is_superhost", "instant_bookable"]:
    if c in df.columns and df[c].notna().any():
        print(f"\n{c} örnekleri:", df[c].dropna().sample(8, random_state=42).tolist())

# Olası hedefler ve önemli kategorikler
for c in ["room_type", "host_is_superhost", "neighbourhood_cleansed", "property_type"]:
    if c in df.columns and df[c].notna().any():
        print(f"\n{c} (ilk 15):\n", df[c].value_counts(dropna=False).head(15))

# Fiyat ve gelir ile ilgili sütunlar (sızıntı adayları)
print("\nFiyat/gelir içeren sütunlar:", [c for c in df.columns
      if any(k in c for k in ["price", "revenue", "estimated"])])

print("\nSayısal özet:\n", df.describe().T.round(2))

# Yorum puanı eksik olan ilanların hiç yorumu yok mu?
eksik_puan = df["review_scores_rating"].isna()
print("\nPuanı eksik ilanlarda yorum sayısı dağılımı:\n",
      df.loc[eksik_puan, "number_of_reviews"].value_counts().head())

# Fiyatı eksik olan satırlarda gelir de mi eksik?
print("\nFiyat eksik & gelir eksik aynı satırlar mı?",
      (df["price"].isna() == df["estimated_revenue_l365d"].isna()).all())