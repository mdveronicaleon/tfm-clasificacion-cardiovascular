"""
01_eda.py — Análisis exploratorio inicial del dataset heart.csv (UCI Heart Disease, Cleveland)
TFM: Clasificación de enfermedades cardiovasculares
"""
import pandas as pd
import numpy as np
from pathlib import Path

# Rutas relativas a la raíz del repositorio (reproducible en cualquier equipo)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "heart.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

# Se leen también los "?" que usa el fichero original de UCI para los valores ausentes
df = pd.read_csv(DATA, na_values="?")

print("=== Forma del dataset ===")
print(df.shape)

print("\n=== Tipos de datos ===")
print(df.dtypes)

print("\n=== Primeras filas ===")
print(df.head())

print("\n=== Estadísticos descriptivos ===")
print(df.describe().T)

print("\n=== Valores únicos por columna (para detectar categóricas y códigos especiales) ===")
for col in df.columns:
    uniq = sorted(df[col].unique())
    print(f"{col}: n_unique={len(uniq)} -> {uniq if len(uniq) <= 15 else uniq[:15]+['...']}")

print("\n=== Nulos explícitos (NaN) ===")
print(df.isna().sum())

# Nota sobre valores ausentes: el fichero original processed.cleveland.data de UCI tiene
# 6 registros con valores ausentes ("?"): 4 en 'ca' y 2 en 'thal'. En la versión de heart.csv
# empleada en este trabajo esos 6 valores ya vienen imputados con la moda de cada variable
# (ca = 0; thal = 3), por lo que se conservan los 303 pacientes.
print("\n=== Frecuencias de ca y thal (comprobación de la imputación por la moda) ===")
print(df["ca"].value_counts().sort_index())
print(df["thal"].value_counts().sort_index())

print("\n=== Distribución de la variable objetivo 'num' (0=sin enfermedad, 1-4=grados de enfermedad) ===")
print(df["num"].value_counts().sort_index())
print("\nBinarizada (0 vs 1+):")
print((df["num"] > 0).value_counts())

print("\n=== Posibles valores faltantes disfrazados (0 en variables donde 0 no es fisiológicamente válido) ===")
for col in ["trestbps", "chol", "thalach"]:
    n_zero = (df[col] == 0).sum()
    print(f"{col}: ceros = {n_zero}")

print("\n=== Filas duplicadas ===")
print(df.duplicated().sum())

df.to_pickle(OUT / "heart_raw.pkl")
print("\nGuardado heart_raw.pkl")
