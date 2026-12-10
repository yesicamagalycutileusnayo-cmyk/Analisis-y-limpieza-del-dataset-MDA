# Minería de Datos para la Toma de Decisiones en Bolivia: Empleo y Migración Interna (EH2025)

Código desarrollado para el **Proyecto Final (Hito 5)** de la materia de **Minería de Datos** (Ingeniería de Sistemas, UNIFRANZ - Sede El Alto), siguiendo la metodología **CRISP-DM** sobre la **Encuesta de Hogares 2025 (EH2025)** del Instituto Nacional de Estadística de Bolivia (INE, catálogo ANDA, ficha 256).

## 📊 Resumen del Proyecto

El estudio analiza la relación entre **empleo**, **informalidad laboral**, **ingresos** y **migración interna** en Bolivia, combinando análisis exploratorio, agrupamiento territorial (UPM), clasificación y regresión en Python.

* **Dataset base:** Encuesta de Hogares 2025 (INE - ANDA, ficha 256), con factor de expansión poblacional (~12 millones de personas representadas) y 1.088 Unidades Primarias de Muestreo (UPM) en 9 departamentos y áreas urbana/rural.
* **Hallazgo central:** El desempleo abierto ponderado es bajo (4,3 %), pero la informalidad laboral (definida operativamente como no asalariado con aporte a la AFP) alcanza el 88,1 % de los ocupados, con marcadas brechas territoriales, educativas y de ingreso.

---

## 🧹 Antes y Después del Dataset (Limpieza y Depuración)

En el proyecto se auditaron los vacíos estructurales (saltos de cuestionario que no aplican a todos los encuestados), se marcaron casos extremos mediante banderas y se depuraron las inconsistencias reales para construir el conjunto final de trabajo (`EH2025_limpio_final.csv`):

| Aspecto | Antes (Auditoría inicial / 39.485 filas) | Después (Dataset limpio final / 39.380 filas, 57 columnas) |
| :--- | :--- | :--- |
| **Filas** | 39.485 filas (con 63 duplicados exactos y 42 faltantes reales) | **39.380 filas** (sin duplicados exactos ni faltantes reales en variables clave) |
| **Duplicados exactos** | 63 filas repetidas en las 57 columnas (0,16 %) | **0** (eliminados con `drop_duplicates()`, con declaración del riesgo sin ID único de persona) |
| **Faltantes reales** | 42 filas sin dato de pobreza (21) o lugar de nacimiento (21) (0,11 %) | **0** (eliminadas para evitar imputar variables críticas) |
| **Faltantes estructurales** | Presentes por salto de cuestionario (edad, ocupación, AFP, migración, ingresos) | **Conservados y diferenciados** (`"No aplica"` en texto o `NaN` en numéricas/0-1, sin inventar datos) |
| **Horas semanales (`horas_semana`)** | 515 registros > 84 h/semana (casos extremos hasta 168 h) | Recortados a **84 h** y marcados con `flag_horas_extremas` |
| **Ingreso laboral (`ingreso_laboral`)** | Asimétrico con 956 valores extremos (regla de Tukey, 4,9 %) | Conservados por ser reales; trabajados con transformación logarítmica y winsorización (`p1`–`p99`) |
| **Unidades territoriales (`upm`)** | 1.088 UPM en total | **848 UPM** en análisis principal (240 con muestra pequeña < 15 en PEA/ocupados marcadas aparte) |

---

## 🔍 Análisis y Modelos Implementados

1. **Análisis Exploratorio (EDA) e Ingeniería de Variables:**
   * Tasas ponderadas con factor de expansión e intervalos de confianza del 95 % (tamaño efectivo de Kish e intervalo de Wilson).
   * Correlaciones de Spearman entre indicadores por UPM, matriz origen-destino de migración interna y construcción del **Índice de Vulnerabilidad Laboral Territorial (IVLT, 0–100)**.
2. **P1 — Agrupamiento Territorial (Clustering):**
   * Comparación de **K-Means**, **Jerárquico (Ward)** y **Mezcla Gaussiana (GMM)** sobre tasas por UPM (`k = 4` perfiles territoriales).
3. **P2 — Clasificación de Informalidad:**
   * Comparación de **Regresión Logística**, **Random Forest** y **Gradient Boosting** en tres bloques de variables (Escenario A: persona y territorio; Escenario B: + trabajo; Escenario C: + tamaño del establecimiento como cota superior), con división agrupada por hogar (`GroupShuffleSplit` / `GroupKFold`).
4. **P3 — Regresión del Ingreso Laboral:**
   * Modelos **Ridge** y **Random Forest** sobre `log_ingreso_laboral` y análisis de brechas asociadas.
5. **P4 y P5 — Riesgo de Desempleo y Migración Interna Reciente:**
   * Clasificación, evaluación por deciles de riesgo (*lift*), ajuste de umbral de decisión y análisis de errores/sesgos por subgrupos.

---

## 🛠️ Herramientas y Librerías

* **Lenguaje:** Python
* **Librerías:** `pandas`, `numpy`, `matplotlib`, `scikit-learn` (y utilidades como `joblib` para exportación de modelos/tablas)

---

## ⚠️ Nota Metodológica y Ética

Los resultados provienen de una encuesta transversal de un solo año (EH2025) y de definiciones operativas declaradas en el informe; muestran patrones y asociaciones para focalización territorial y análisis académico, no relaciones causales ni criterios de decisión individual[cite: 1].
