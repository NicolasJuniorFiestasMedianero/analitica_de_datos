"""
PA2 - Analítica de Datos (GRUPO 04)
Paso 4: Entrenar y comparar 6 algoritmos de clasificación (target: ítem desierto/nulo/cancelado).

Preprocesamiento (dentro de un Pipeline, para evitar fuga de datos):
  numéricas -> imputación por mediana + StandardScaler
  categóricas -> imputación 'Sin dato' + One-Hot (categorías raras < 1 % agrupadas)
Validación: hold-out estratificado 80/20 + validación cruzada estratificada de 5 pliegues (AUC).
Robustez : validación temporal (entrena 2018-2023, prueba 2024-2025).

Salidas: models/modelo_final.joblib, models/metricas.json, reports/figuras/*.png
Uso:     python -I src/04_entrenar_modelos.py
"""
import json
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from config import (BINARIAS, CATEGORICAS, DATASET, FIGURAS, MODELOS, NUMERICAS, PREDICTORES,
                    SEMILLA, TARGET)

MODELOS.mkdir(exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET)
X, y = df[PREDICTORES], df[TARGET]


def preprocesador():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), NUMERICAS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Sin dato")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                                sparse_output=False))]), CATEGORICAS),
        ("bin", "passthrough", BINARIAS),
    ])


ALGORITMOS = {
    "Regresión Logística": LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
    "KNN": KNeighborsClassifier(n_neighbors=25, weights="distance"),
    "SVM (RBF)": SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced",
                     random_state=SEMILLA),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=3,
                                            class_weight="balanced_subsample", n_jobs=-1, random_state=SEMILLA),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                    subsample=0.8, random_state=SEMILLA),
}

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
temporal_tr, temporal_te = df.anio <= 2023, df.anio >= 2024

resultados, curvas, pipes = [], {}, {}
for nombre, alg in ALGORITMOS.items():
    pipe = Pipeline([("prep", preprocesador()), ("modelo", clone(alg))])
    t0 = time.time()
    auc_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
    pipe.fit(X_tr, y_tr)
    seg_entreno = time.time() - t0
    p = pipe.predict_proba(X_te)[:, 1]
    yhat = (p >= 0.5).astype(int)
    # validación temporal
    pt = Pipeline([("prep", preprocesador()), ("modelo", clone(alg))]).fit(X[temporal_tr], y[temporal_tr])
    auc_temp = roc_auc_score(y[temporal_te], pt.predict_proba(X[temporal_te])[:, 1])
    t1 = time.time(); pipe.predict_proba(X_te.iloc[:1]); ms_pred = 1000 * (time.time() - t1)
    resultados.append({
        "modelo": nombre, "accuracy": accuracy_score(y_te, yhat), "precision": precision_score(y_te, yhat),
        "recall": recall_score(y_te, yhat), "f1": f1_score(y_te, yhat), "auc": roc_auc_score(y_te, p),
        "auc_cv_media": auc_cv.mean(), "auc_cv_std": auc_cv.std(), "auc_temporal_2024_25": auc_temp,
        "seg_entrenamiento": seg_entreno, "ms_prediccion": ms_pred,
        "matriz_confusion": confusion_matrix(y_te, yhat).tolist(),
    })
    curvas[nombre] = roc_curve(y_te, p)
    pipes[nombre] = pipe
    print(f"{nombre:22s} AUC={resultados[-1]['auc']:.3f}  CV={auc_cv.mean():.3f}±{auc_cv.std():.3f}  "
          f"temporal={auc_temp:.3f}  F1={resultados[-1]['f1']:.3f}")

tabla = pd.DataFrame(resultados).sort_values("auc_cv_media", ascending=False)
mejor = tabla.iloc[0]["modelo"]
print("\nModelo seleccionado (mayor AUC en validación cruzada):", mejor)

# ---- Curva ROC comparativa
plt.figure(figsize=(7, 6))
for nombre, (fpr, tpr, _) in curvas.items():
    auc = tabla.set_index("modelo").loc[nombre, "auc"]
    plt.plot(fpr, tpr, lw=2.5 if nombre == mejor else 1.4, label=f"{nombre} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC = 0.5)")
plt.xlabel("Tasa de falsos positivos (1 − especificidad)")
plt.ylabel("Tasa de verdaderos positivos (sensibilidad)")
plt.title("Curva ROC – predicción de ítems desiertos (conjunto de prueba)")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(FIGURAS / "roc_comparativa.png", dpi=150)

# ---- Modelo final: se reentrena con TODOS los datos y se guarda con metadatos para la app
final = Pipeline([("prep", preprocesador()), ("modelo", clone(ALGORITMOS[mejor]))]).fit(X, y)
joblib.dump(final, MODELOS / "modelo_final.joblib", compress=3)

# Importancia por permutación agregada por variable original (interpretable en el informe)
from sklearn.inspection import permutation_importance
imp = permutation_importance(pipes[mejor], X_te, y_te, scoring="roc_auc", n_repeats=10,
                             random_state=SEMILLA, n_jobs=-1)
importancia = (pd.Series(imp.importances_mean, index=PREDICTORES).sort_values(ascending=False))

# Umbral que maximiza F1 de la clase "desierto" (prioriza detectar riesgo sobre exactitud global)
p_mejor = pipes[mejor].predict_proba(X_te)[:, 1]
umbrales = np.round(np.arange(0.05, 0.96, 0.01), 2)
f1s = [f1_score(y_te, (p_mejor >= u).astype(int)) for u in umbrales]
umbral = float(umbrales[int(np.argmax(f1s))])
yu = (p_mejor >= umbral).astype(int)
print(f"\nUmbral F1-óptimo: {umbral:.2f}  recall={recall_score(y_te, yu):.3f}  "
      f"precision={precision_score(y_te, yu):.3f}  F1={max(f1s):.3f}")

opciones = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAS}
tasas = {c: df.groupby(c)[TARGET].agg(["mean", "size"]).round(4).to_dict(orient="index")
         for c in CATEGORICAS + ["n_convocatoria", "anio"]}
meta = {
    "umbral_f1": umbral,
    "umbral_metricas": {"recall": recall_score(y_te, yu), "precision": precision_score(y_te, yu),
                        "f1": f1_score(y_te, yu), "matriz_confusion": confusion_matrix(y_te, yu).tolist()},
    "roc": {n: {"fpr": np.round(f, 4).tolist(), "tpr": np.round(t, 4).tolist()} for n, (f, t, _) in curvas.items()},
    "tasas_por_categoria": {c: {str(k): v for k, v in d.items()} for c, d in tasas.items()},
    "modelo_seleccionado": mejor, "n_registros": int(len(df)), "tasa_desierto": float(y.mean()),
    "periodo": f"{int(df.anio.min())}-{int(df.anio.max())}",
    "comparacion": tabla.to_dict(orient="records"),
    "importancia_permutacion": importancia.round(4).to_dict(),
    "opciones_categoricas": opciones,
    "medianas": {c: float(df[c].median()) for c in NUMERICAS},
}
(MODELOS / "metricas.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float),
                                       encoding="utf-8")
print(tabla[["modelo", "accuracy", "precision", "recall", "f1", "auc", "auc_cv_media", "auc_temporal_2024_25"]]
      .round(3).to_string(index=False))
print("\nImportancia (caída de AUC al permutar):\n", importancia.round(4).head(10).to_string())
