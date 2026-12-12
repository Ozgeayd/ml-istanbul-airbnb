import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_validate, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (f1_score, classification_report, ConfusionMatrixDisplay,
                             confusion_matrix, multilabel_confusion_matrix)

from config import RANDOM_STATE, TEST_SIZE, FIG_DIR
from ortak import veri, on_isleme, CLF_SAYISAL, CLF_KATEGORIK, TARGET_CLF

pd.set_option("display.width", 200)
FIG_DIR.mkdir(exist_ok=True)
LABELS = ["Entire home/apt", "Private room", "Hotel room", "Shared room"]

df = veri()
X = df[CLF_SAYISAL + CLF_KATEGORIK]
y = df[TARGET_CLF]

# 1) ÖNCE BÖL — stratify: nadir sınıflar (Hotel %1, Shared %0.6) iki tarafta da aynı oranda
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
print("Eğitim sınıf dağılımı:\n", y_train.value_counts())
print("Test sınıf dağılımı:\n", y_test.value_counts())

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def pipe(model):
    return Pipeline([("prep", on_isleme(CLF_SAYISAL, CLF_KATEGORIK)), ("model", model)])


# 2) ANN mimari/hiperparametre denemesi — YALNIZ eğitimde CV
ann_search = GridSearchCV(
    pipe(MLPClassifier(max_iter=500, early_stopping=True, random_state=RANDOM_STATE)),
    param_grid={"model__hidden_layer_sizes": [(16,), (64,), (128, 64)],
                "model__alpha": [1e-4, 1e-2]},
    scoring="f1_macro", cv=cv, return_train_score=True, n_jobs=-1)
ann_search.fit(X_train, y_train)

res = pd.DataFrame(ann_search.cv_results_)[[
    "param_model__hidden_layer_sizes", "param_model__alpha",
    "mean_train_score", "mean_test_score"]]
res.columns = ["katmanlar", "alpha", "CV_egitim_F1", "CV_dogrulama_F1"]
print("\nANN denemesi (macro-F1):\n", res.round(4).to_string(index=False))
print("Seçilen ANN:", ann_search.best_params_)

# 3) Modeller — RF'yi sınıf ağırlıklı ve ağırlıksız olarak karşılaştırıyoruz
models = {
    "Baseline": pipe(DummyClassifier(strategy="most_frequent")),
    "RF": pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    "RF_balanced": pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                               random_state=RANDOM_STATE, n_jobs=-1)),
    "ANN": ann_search.best_estimator_,
}

rows = []
tahminler = {}
for name, model in models.items():
    cv_f1 = cross_validate(model, X_train, y_train, cv=cv,
                           scoring="f1_macro")["test_score"].mean()
    model.fit(X_train, y_train)
    pred_tr, pred_te = model.predict(X_train), model.predict(X_test)
    tahminler[name] = pred_te
    rows.append([name, cv_f1,
                 f1_score(y_train, pred_tr, average="macro"),
                 f1_score(y_test, pred_te, average="macro")])

    # 4) Test — son değerlendirme
    print(f"\n===== {name} — TEST =====")
    print(classification_report(y_test, pred_te, labels=LABELS, digits=3, zero_division=0))

    cm = confusion_matrix(y_test, pred_te, labels=LABELS)
    print("Karmaşıklık matrisi 4x4 (satır = gerçek, sütun = tahmin):")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))

    # Her sınıf için 2x2: o sınıf = pozitif, diğer 3 sınıf = negatif
    mcm = multilabel_confusion_matrix(y_test, pred_te, labels=LABELS)
    tablo = pd.DataFrame([m.ravel() for m in mcm], index=LABELS,
                         columns=["TN", "FP", "FN", "TP"])[["TP", "FN", "FP", "TN"]]
    print("Sınıf bazında 2x2 değerleri:")
    print(tablo)

    # Görsel 1: 4x4 karmaşıklık matrisi
    ConfusionMatrixDisplay.from_predictions(y_test, pred_te, labels=LABELS, xticks_rotation=25)
    plt.title(f"Karmaşıklık matrisi — {name}")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"clf_cm_{name}.png"); plt.close()

    # Görsel 2: her sınıf için 2x2 matris
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, sinif, m in zip(axes, LABELS, mcm):
        tn, fp, fn, tp = m.ravel()
        kare = np.array([[tp, fn], [fp, tn]])
        ax.imshow(kare, cmap="Blues")
        adlar = [["TP", "FN"], ["FP", "TN"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{adlar[i][j]}\n{kare[i, j]}", ha="center", va="center",
                        fontsize=12, color="white" if kare[i, j] > kare.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Tahmin: pozitif", "Tahmin: negatif"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Gerçek: pozitif", "Gerçek: negatif"])
        ax.set_title(f"Pozitif = {sinif}")
    fig.suptitle(f"Sınıf bazında 2x2 karmaşıklık matrisleri — {name}")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"clf_2x2_{name}.png"); plt.close()

# Görsel 3: RF vs RF_balanced — yüzdelik matrisler yan yana (köşegen = recall)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, name in zip(axes, ["RF", "RF_balanced"]):
    ConfusionMatrixDisplay.from_predictions(
        y_test, tahminler[name], labels=LABELS, normalize="true",
        values_format=".2f", xticks_rotation=25, ax=ax, colorbar=False)
    ax.set_title(f"{name} — satır = %100, köşegen = recall")
plt.tight_layout(); plt.savefig(FIG_DIR / "clf_cm_karsilastirma.png"); plt.close()

table = pd.DataFrame(rows, columns=["Model", "CV_F1", "Egitim_F1", "Test_F1"])
print("\n===== SONUÇ TABLOSU (macro-F1) =====")
print(table.round(4).to_string(index=False))