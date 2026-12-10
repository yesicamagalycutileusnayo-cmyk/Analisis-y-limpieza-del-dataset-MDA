"""Limpieza de la Encuesta de Hogares 2025 (INE): empleo y migración interna.
Uso: python limpieza_EH2025.py   (con el CSV original en la misma carpeta)
"""
import pandas as pd

ENTRADA = "EH2025_Empleo_Migracion.csv"
SALIDA = "EH2025_personas_final.csv"

# low_memory=False: infiere el tipo de cada columna leyendo todo el archivo
df = pd.read_csv(ENTRADA, encoding="utf-8-sig", low_memory=False)
print("Original:", df.shape)

# 1. Columnas: solo se elimina s04f_36_si_no (58 -> 57)
df = df.drop(columns="s04f_36_si_no")

# 2. Duplicados exactos: se conserva la primera aparición
n = len(df)
df = df.drop_duplicates()
print("Duplicados eliminados:", n - len(df))

# 3. Registros sin dato de pobreza O sin lugar de nacimiento
sin_dato = (df["flag_sin_pobreza"] == 1) | (df["flag_sin_lugar_nac"] == 1)
print("Sin pobreza:", (df["flag_sin_pobreza"] == 1).sum(),
      "| Sin lugar de nacimiento:", (df["flag_sin_lugar_nac"] == 1).sum(),
      "| Eliminados:", sin_dato.sum())
df = df[~sin_dato].copy()

# 4. "No aplica" SOLO en columnas de texto; las numéricas conservan NaN
cols_texto = ["categoria_ocupacional", "sector", "grupo_ocupacional",
              "rama_actividad", "aporta_afp"]
df[cols_texto] = df[cols_texto].fillna("No aplica")

# 5. Horas semanales: tope de 84 (clip no altera los NaN)
print("Horas recortadas:", (df["horas_semana"] > 84).sum())
df["horas_semana"] = df["horas_semana"].clip(upper=84)

# 6. Ingresos altos: no se elimina a nadie. Para analizar ingresos usar
#    ingreso_laboral_w (tope 16000) o log_ingreso_laboral.

# 7. Menores: se conservan en el archivo. El filtro edad >= 14 se aplica
#    solo al analizar empleo; el trabajo infantil se reporta aparte.
empleo = df[df["edad"] >= 14]
infantil = df[df["flag_trabajo_infantil"] == 1]

# Verificaciones
assert df.shape[1] == 57
assert df.duplicated().sum() == 0
assert not (df["horas_semana"] > 84).any()

df.to_csv(SALIDA, index=False, encoding="utf-8-sig")
print("FINAL (filas, columnas):", df.shape)
print("Base de empleo (edad >= 14):", len(empleo))
print("Casos de trabajo infantil:", len(infantil))
