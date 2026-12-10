# An-lisis-y-limpieza-del-dataset-MDA
# Análisis y Modelo Predictivo: Empleo y Migración

Repositorio del código desarrollado para el Proyecto Final de la materia de **Minería de Datos**. Contiene los scripts y notebooks correspondientes al diagnóstico inicial, limpieza de datos, análisis exploratorio (EDA) y entrenamiento del modelo predictivo sobre empleo y migración.

## 📋 Contenido del Repositorio

* `01_limpieza_datos.ipynb` *(o `.py`)*: Detección de inconsistencias, tratamiento de valores nulos, estandarización de variables y generación del dataset limpio.
* `02_analisis_exploratorio.ipynb` *(o `.py`)*: Estadísticas descriptivas, visualización de distribuciones, correlaciones y hallazgos principales.
* `03_modelo_predictivo.ipynb` *(o `.py`)*: Entrenamiento, validación y evaluación de métricas del modelo predictivo.

---

## 🧹 Proceso de Limpieza (Antes y Después)

Durante la revisión inicial del dataset se detectaron diversas inconsistencias que fueron depuradas antes de pasar al análisis y modelado.

### Comparativa del Dataset

| Aspecto | Antes (Dataset Crudo) | Después (Dataset Limpio) |
| :--- | :--- | :--- |
| **Registros (filas)** | `[Ej. 15,420]` | `[Ej. 14,890]` |
| **Variables (columnas)** | `[Ej. 35]` | `[Ej. 22 relevantes]` |
| **Valores nulos / faltantes** | `[Ej. Presentes en ingresos y edad]` | `[Ej. Imputados / eliminados según criterio]` |
| **Inconsistencias** | `[Ej. Categorías duplicadas, formatos mixtos, valores atípicos]` | `[Ej. Etiquetas estandarizadas y tipos de datos corregidos]` |
| **Estado** | No apto para modelado | Listo para EDA y entrenamiento |

### Principales correcciones aplicadas
* **Eliminación de duplicados** y registros con información crítica incompleta.
* **Estandarización de categorías** en variables de empleo y migración.
* **Corrección de tipos de datos** (conversión de texto a valores numéricos/categóricos).
* **Tratamiento de valores atípicos (outliers)** y codificación de variables para el modelo.

---

## 🛠️ Tecnologías Utilizadas

* **Lenguaje:** Python 3
* **Librerías principales:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` *(ajusta según las que usaste)*

## 🚀 Cómo ejecutar el código

1. Clonar este repositorio:
   ```bash
   git clone [https://github.com/tu-usuario/tu-repositorio.git](https://github.com/tu-usuario/tu-repositorio.git)
