import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error, f1_score

from config import RANDOM_STATE, TEST_SIZE
from ortak import (veri, regresyon_verisi, on_isleme, REG_SAYISAL, REG_KATEGORIK,
                   CLF_SAYISAL, CLF_KATEGORIK, TARGET_REG, TARGET_CLF)

pd.set_option("display.width", 200)


def reg_skor(data, sayisal, kategorik, tr, te):
    m = Pipeline([("prep", on_isleme(sayisal, kategorik)),
                  ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))])
    cols = sayisal + kategorik
    m.fit(data.loc[tr, cols], data.loc[tr, TARGET_REG])
    p = m.predict(data.loc[te, cols])
    y = data.loc[te, TARGET_REG]
    return r2_score(y, p), mean_absolute_error(np.exp(y), np.exp(p))


def clf_skor(data, sayisal, kategorik, tr, te):
    m = Pipeline([("prep", on_isleme(sayisal, kategorik)),
                  ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                   random_state=RANDOM_STATE, n_jobs=-1))])
    cols = sayisal + kategorik
    m.fit(data.loc[tr, cols], data.loc[tr, TARGET_CLF])
    return f1_score(data.loc[te, TARGET_CLF], m.predict(data.loc[te, cols]), average="macro")


dfr = regresyon_verisi()
dfc = veri()

# Ana betiklerle aynı rastgele bölmeler
tr_r, te_r = train_test_split(dfr.index, test_size=TEST_SIZE, random_state=RANDOM_STATE)
tr_c, te_c = train_test_split(dfc.index, test_size=TEST_SIZE, stratify=dfc[TARGET_CLF],
                              random_state=RANDOM_STATE)

# ============ DENEY A: Regresyon — fiyattan türetilmiş sütunlar ============
rows = []
for ad, ek in [("Temiz (kullandığımız)", []),
               ("+ estimated_revenue_l365d", ["estimated_revenue_l365d"]),
               ("+ price_quote_price_per_night", ["price_quote_price_per_night"])]:
    r2, mae = reg_skor(dfr, REG_SAYISAL + ek, REG_KATEGORIK, tr_r, te_r)
    rows.append([ad, r2, mae])
print("===== DENEY A: Regresyon (RF), test =====")
print(pd.DataFrame(rows, columns=["Özellik seti", "R2_log", "MAE_TL"]).round(3).to_string(index=False))

# ============ DENEY B: Sınıflandırma — room_type'ı sızdıran sütunlar ============
ODA_SAYILARI = ["calculated_host_listings_count_entire_homes",
                "calculated_host_listings_count_private_rooms",
                "calculated_host_listings_count_shared_rooms"]
rows = []
for ad, s_ek, k_ek in [("Temiz (kullandığımız)", [], []),
                       ("+ property_type", [], ["property_type"]),
                       ("+ oda tipine göre ev sahibi sayıları", ODA_SAYILARI, [])]:
    rows.append([ad, clf_skor(dfc, CLF_SAYISAL + s_ek, CLF_KATEGORIK + k_ek, tr_c, te_c)])
print("\n===== DENEY B: Sınıflandırma (RF balanced), test macro-F1 =====")
print(pd.DataFrame(rows, columns=["Özellik seti", "Test_macroF1"]).round(4).to_string(index=False))

# ============ DENEY C: Rastgele bölme vs ev sahibine göre bölme ============
ortak_ev_sahibi = dfr.loc[te_r, "host_id"].isin(dfr.loc[tr_r, "host_id"]).mean()
print(f"\nRastgele bölmede, test ilanlarının %{100 * ortak_ev_sahibi:.1f}'inin ev sahibi eğitimde de var")
print("En çok ilanı olan ev sahibinin ilan sayısı:", dfr["host_id"].value_counts().max())

gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
g_tr_r, g_te_r = next(gss.split(dfr, groups=dfr["host_id"]))
g_tr_r, g_te_r = dfr.index[g_tr_r], dfr.index[g_te_r]
g_tr_c, g_te_c = next(gss.split(dfc, groups=dfc["host_id"]))
g_tr_c, g_te_c = dfc.index[g_tr_c], dfc.index[g_te_c]

rows = []
for ad, (a, b, c, d) in [("Rastgele", (tr_r, te_r, tr_c, te_c)),
                         ("Ev sahibine göre (GroupShuffleSplit)", (g_tr_r, g_te_r, g_tr_c, g_te_c))]:
    r2, mae = reg_skor(dfr, REG_SAYISAL, REG_KATEGORIK, a, b)
    f1 = clf_skor(dfc, CLF_SAYISAL, CLF_KATEGORIK, c, d)
    rows.append([ad, len(b), r2, mae, f1])
print("\n===== DENEY C: Bölme yöntemi (temiz özellikler) =====")
print(pd.DataFrame(rows, columns=["Bölme", "n_test_reg", "Reg_R2_log", "Reg_MAE_TL",
                                  "Sinif_macroF1"]).round(3).to_string(index=False))