import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             mean_absolute_percentage_error)

from config import RANDOM_STATE, TEST_SIZE, FIG_DIR
from ortak import regresyon_verisi, on_isleme, REG_SAYISAL, REG_KATEGORIK, TARGET_REG

pd.set_option("display.width", 220)
FIG_DIR.mkdir(exist_ok=True)

df = regresyon_verisi()
X = df[REG_SAYISAL + REG_KATEGORIK]
y = df[TARGET_REG]                       # log(fiyat)
print("Regresyon satırı:", len(df), "| fiyat aralığı:", df["price"].min(), "-", df["price"].max(), "TL")

# 1) Önce böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def pipe(model):
    return Pipeline([("prep", on_isleme(REG_SAYISAL, REG_KATEGORIK)), ("model", model)])


# 2) Ayar seçimleri — yalnız eğitimde CV
ridge_search = GridSearchCV(pipe(Ridge()), {"model__alpha": [0.1, 1, 10, 100]},
                            scoring="neg_root_mean_squared_error", cv=cv)
ridge_search.fit(X_train, y_train)
print("Seçilen Ridge alpha:", ridge_search.best_params_)

# RF: yaprak büyüklüğü aşırı uyumu kontrol eder (büyük yaprak = daha az ezber)
rf_search = GridSearchCV(
    pipe(RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    {"model__min_samples_leaf": [1, 5, 20]},
    scoring="neg_root_mean_squared_error", cv=cv, return_train_score=True)
rf_search.fit(X_train, y_train)
r = pd.DataFrame(rf_search.cv_results_)
print("\nRF yaprak denemesi (log-RMSE, düşük = iyi):")
print(pd.DataFrame({"min_samples_leaf": r["param_model__min_samples_leaf"],
                    "CV_egitim": -r["mean_train_score"],
                    "CV_dogrulama": -r["mean_test_score"]}).round(4).to_string(index=False))
print("Seçilen RF:", rf_search.best_params_)

models = {
    "Baseline": pipe(DummyRegressor(strategy="mean")),
    "Ridge": ridge_search.best_estimator_,
    "RandomForest": rf_search.best_estimator_,
}


def metrikler(y_log, pred_log):
    """R² log ölçekte; MAE/MSE/RMSE/MAPE TL'ye geri çevrilerek."""
    tl, p_tl = np.exp(y_log), np.exp(pred_log)
    mse = mean_squared_error(tl, p_tl)
    return {"R2": r2_score(y_log, pred_log),
            "MAE": mean_absolute_error(tl, p_tl), "MSE": mse, "RMSE": np.sqrt(mse),
            "MAPE": 100 * mean_absolute_percentage_error(tl, p_tl)}


rows = []
fig, axes = plt.subplots(1, len(models), figsize=(15, 4.5))
for ax, (name, model) in zip(axes, models.items()):
    cv_rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                               scoring="neg_root_mean_squared_error").mean()
    model.fit(X_train, y_train)
    pred_te = model.predict(X_test)
    m_tr = metrikler(y_train, model.predict(X_train))
    m_te = metrikler(y_test, pred_te)

    rows.append({"Model": name, "CV_logRMSE": f"{cv_rmse:.3f}",
                 "MAE (TL)": f"{m_tr['MAE']:,.0f} / {m_te['MAE']:,.0f}",
                 "MSE (TL²)": f"{m_tr['MSE']:.2e} / {m_te['MSE']:.2e}",
                 "RMSE (TL)": f"{m_tr['RMSE']:,.0f} / {m_te['RMSE']:,.0f}",
                 "R2 (log)": f"{m_tr['R2']:.3f} / {m_te['R2']:.3f}",
                 "MAPE %": f"{m_tr['MAPE']:.1f} / {m_te['MAPE']:.1f}"})

    ax.scatter(y_test, pred_te, s=3, alpha=0.3)
    lim = [y.min(), y.max()]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_title(f"{name} (test R² = {m_te['R2']:.3f})")
    ax.set_xlabel("Gerçek log(fiyat)"); ax.set_ylabel("Tahmin log(fiyat)")

plt.tight_layout(); plt.savefig(FIG_DIR / "reg_gercek_tahmin.png"); plt.close()

print("\n===== SONUÇ TABLOSU (eğitim / test) =====")
print(pd.DataFrame(rows).to_string(index=False))