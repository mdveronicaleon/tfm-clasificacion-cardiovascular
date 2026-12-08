"""
08_bootstrap_ic.py — Estimación de la incertidumbre de los resultados
- Intervalos de confianza al 95 % (bootstrap, 2000 remuestreos) del AUC-ROC en el conjunto de test
  para los seis modelos, y de exactitud, sensibilidad y especificidad del modelo final.
- Validación cruzada estratificada repetida (5 particiones x 10 repeticiones) sobre el conjunto de
  entrenamiento, para comprobar la estabilidad del ranking de modelos.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

data = joblib.load(OUT / "processed_data.joblib")
X_train, X_test = data["X_train"], data["X_test"]
y_train, y_test = data["y_train"], data["y_test"]
models = joblib.load(OUT / "fitted_models.joblib")
final_model = joblib.load(OUT / "modelo_final_logreg.joblib")

rng = np.random.default_rng(42)
N_BOOT = 2000
n = len(y_test)
boot_idx = []
while len(boot_idx) < N_BOOT:
    idx = rng.integers(0, n, n)
    if len(np.unique(y_test[idx])) == 2:  # cada remuestreo debe contener ambas clases
        boot_idx.append(idx)


def ic95(values):
    return np.percentile(values, 2.5), np.percentile(values, 97.5)


# 1. IC 95 % del AUC-ROC en test para los seis modelos
rows = []
for name, model in models.items():
    proba = model.predict_proba(X_test)[:, 1]
    aucs = [roc_auc_score(y_test[i], proba[i]) for i in boot_idx]
    lo, hi = ic95(aucs)
    rows.append({"Modelo": name, "AUC-ROC test": roc_auc_score(y_test, proba),
                 "IC95 inferior": lo, "IC95 superior": hi})
auc_df = pd.DataFrame(rows).sort_values("AUC-ROC test", ascending=False)

# 2. IC 95 % de las métricas del modelo final (Regresión Logística optimizada)
pred = final_model.predict(X_test)
proba = final_model.predict_proba(X_test)[:, 1]


def metricas(yt, yp, pr):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {"Exactitud": (tp + tn) / len(yt), "Sensibilidad": tp / (tp + fn),
            "Especificidad": tn / (tn + fp), "AUC-ROC": roc_auc_score(yt, pr)}


punto = metricas(y_test, pred, proba)
boot = pd.DataFrame([metricas(y_test[i], pred[i], proba[i]) for i in boot_idx])
final_df = pd.DataFrame({
    "Métrica": list(punto),
    "Valor": list(punto.values()),
    "IC95 inferior": [ic95(boot[m])[0] for m in punto],
    "IC95 superior": [ic95(boot[m])[1] for m in punto],
})

# 3. Validación cruzada repetida (5 x 10) sobre el conjunto de entrenamiento
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
rows = []
for name, model in models.items():
    s = cross_val_score(clone(model), X_train, y_train, cv=rcv, scoring="roc_auc")
    rows.append({"Modelo": name, "AUC-ROC media": s.mean(), "Desv. típica": s.std()})
rcv_df = pd.DataFrame(rows).sort_values("AUC-ROC media", ascending=False)

pd.set_option("display.float_format", lambda x: f"{x:.3f}")
print("=== AUC-ROC en test con IC 95 % (bootstrap, 2000 remuestreos) ===")
print(auc_df.to_string(index=False))
print("\n=== Modelo final (Regresión Logística optimizada): métricas en test con IC 95 % ===")
print(final_df.to_string(index=False))
print("\n=== Validación cruzada repetida (5 particiones x 10 repeticiones) sobre train ===")
print(rcv_df.to_string(index=False))

auc_df.to_csv(OUT / "ic95_auc_test.csv", index=False)
final_df.to_csv(OUT / "ic95_modelo_final.csv", index=False)
rcv_df.to_csv(OUT / "cv_repetida_auc.csv", index=False)
