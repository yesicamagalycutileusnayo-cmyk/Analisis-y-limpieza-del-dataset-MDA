# ============================================================
#  HITO 5 - PROYECTO FINAL: EMPLEO Y MIGRACION INTERNA EN BOLIVIA
#  Fuente: INE - Encuesta de Hogares 2025 (ANDA, ficha 256)
#  Archivo: EH2025_limpio_final.csv  (39.380 personas x 57 columnas, ya sin duplicados ni vacios clave)
#  Autora: Yesica Cutile Usnayo
#  Librerias: pandas, numpy, matplotlib, scikit-learn (nada mas)
#  MEJORA: cada figura (1-22) lleva un recuadro de EXPLICACION (que es / como leerla / que
#  muestra) con cifras calculadas de los datos, se guarda en resultados/figuras/ y se arma
#  un guion de exposicion. Paso 19 nuevo: como aplicar el modelo en un SISTEMA.
# ============================================================
# Cada bloque "# %%" es una celda (Colab / Jupyter / VS Code).
# Ejecuta de arriba hacia abajo. Todo es reproducible (SEED = 42).

# %% ------------------------------------------------------------
# PASO 1: IMPORTAR LIBRERIAS Y CONFIGURAR ESTILO DE GRAFICAS
# ---------------------------------------------------------------
import os
import textwrap
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier)
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             recall_score, precision_score, balanced_accuracy_score,
                             accuracy_score, confusion_matrix, roc_curve,
                             precision_recall_curve, mean_absolute_error,
                             mean_squared_error, r2_score, make_scorer,
                             silhouette_score, davies_bouldin_score,
                             adjusted_rand_score)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

# Paleta unica para todo el informe (consistencia visual)
AZUL, NARANJA, VERDE, ROJO, GRIS, MORADO = ("#1F5C99", "#E07B39", "#3C9D6B",
                                            "#C0392B", "#7F8C8D", "#7D5BA6")
COLORES = [AZUL, NARANJA, VERDE, ROJO, MORADO, "#17A2B8", "#B8860B", GRIS]
COL9 = COLORES + ["#222222"]                      # 9 colores: uno por departamento
CMAP_SEC = LinearSegmentedColormap.from_list("sec", ["#F4F8FC", "#8DB8E0", AZUL, "#0B2E52"])
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.labelsize": 9, "legend.frameon": False,
    "font.size": 9, "axes.prop_cycle": plt.cycler(color=COLORES)})
FUENTE = "Fuente: INE, Encuesta de Hogares 2025. Elaboracion propia."
os.makedirs("resultados/figuras", exist_ok=True)   # tablas y figuras en PNG



GUION = []          # aqui se acumula el texto de cada figura para armar el guion de exposicion


def explicar(fig, n, que, leer, concl, guardar=True):
    """Agrega a la figura un recuadro con su EXPLICACION en palabras simples:
       QUE ES (que grafico es), COMO LEERLO (que significan ejes, colores, barras) y
       QUE MUESTRA (el hallazgo, con numeros calculados de los datos).
       Tambien guarda la figura en PNG, imprime el texto y lo suma al guion de exposicion."""
    w, h = fig.get_size_inches()
    parrafos = [("QUE ES: ", que), ("COMO LEERLA: ", leer), ("QUE MUESTRA: ", concl)]
    lineas = []
    for et, tx in parrafos:
        lineas += textwrap.wrap(et + tx, int(w * 15.5))
    extra = len(lineas) * 0.155 + 0.65                 # pulgadas que se agregan abajo
    H = h + extra; f = h / H; base = extra / H
    fig.set_size_inches(w, H)
    for a in fig.axes:                                  # baja y reescala todo lo que ya estaba
        p = a.get_position(); a.set_position([p.x0, base + p.y0 * f, p.width, p.height * f])
    if getattr(fig, "_suptitle", None) is not None:
        x, y = fig._suptitle.get_position(); fig._suptitle.set_position((x, base + y * f))
    fig.text(0.012, 0.33 / H, "\n".join(lineas), fontsize=8.5, ha="left", va="bottom",
             linespacing=1.3, bbox=dict(boxstyle="round,pad=0.5", fc="#F4F8FC", ec=AZUL, lw=0.8))
    fig.text(0.012, 0.05 / H, FUENTE, fontsize=7, color=GRIS, ha="left", va="bottom")
    titulo = fig._suptitle.get_text() if getattr(fig, "_suptitle", None) is not None else fig.axes[0].get_title()
    GUION.append((n, titulo, que, leer, concl))
    print(f"\n[Figura {n}] {titulo}\n  Que es: {que}\n  Como leerla: {leer}\n  Que muestra: {concl}")
    if guardar:
        fig.savefig(f"resultados/figuras/figura_{n:02d}.png", dpi=150)


def pie(fig, texto=FUENTE):
    """Pone la fuente al pie de cada figura."""
    fig.text(0.01, 0.005, texto, fontsize=7, color=GRIS, ha="left", va="bottom")


# %% ------------------------------------------------------------
# PASO 2: CARGAR LOS DATOS
# ---------------------------------------------------------------
# En Colab: from google.colab import drive; drive.mount('/content/drive')
RUTA = next((r for r in ["EH2025_limpio_final.csv", "EH2025_personas_final.csv",
                         "EH2025_limpio_personas.csv"] if os.path.exists(r)), "EH2025_limpio_final.csv")     # cambia por tu ruta
df = pd.read_csv(RUTA, encoding="utf-8-sig")      # utf-8-sig quita el BOM
print("Filas:", df.shape[0], "| Columnas:", df.shape[1])
print("Hogares:", df.hogar_id.nunique(), "| UPM:", df.upm.nunique())
print("Poblacion que representa la muestra (suma del factor):",
      f"{df.factor.sum():,.0f}")

# %% ------------------------------------------------------------
# PASO 3: COMPRENSION Y CALIDAD DE LOS DATOS
# ---------------------------------------------------------------
# 3.1 Faltantes: cuantos hay y POR QUE (la mayoria son estructurales)
causa = {
    "anio_llegada": "Solo responden migrantes de los ultimos 5 anios",
    "anios_estudio": "Menores de 6 anios (no aplica)",
    "categoria_ocupacional": "Solo responden los ocupados",
    "n_personas_establecimiento": "No ocupados + empleadas del hogar",
    "aporta_afp": "Solo se pregunta a asalariados",
    "grupo_ocupacional": "Solo responden los ocupados",
    "rama_actividad": "Solo responden los ocupados",
    "sector": "Solo responden los ocupados",
    "horas_semana": "Solo ocupados (las >84 h ya se recortaron a 84)",
    "ingreso_laboral": "No ocupados + familiares sin remuneracion",
    "ingreso_laboral_w": "Igual que ingreso_laboral",
    "log_ingreso_laboral": "Igual que ingreso_laboral",
    "ingreso_hogar_pc": "Empleadas del hogar (no son miembros del hogar)",
    "pobre": "Empleadas del hogar (no son miembros del hogar)",
    "informal": "Solo definida para ocupados",
    "cuenta_propia": "Solo definida para ocupados",
    "familiar_sin_remuneracion": "Solo definida para ocupados",
    "aporta_afp_bin": "Solo asalariados",
    "migrante_nacimiento": "21 ninios sin dato de lugar de nacimiento",
    "migrante_5a": "Ninios < 5 anios (aun no habian nacido)",
    "migrante_interno_5a": "Ninios < 5 anios (aun no habian nacido)"}
nul = df.isna().sum()
nul = nul[nul > 0].sort_values(ascending=False)
aud = pd.DataFrame({"vacios": nul, "pct": (nul / len(df) * 100).round(1)})
aud["causa"] = aud.index.map(causa).fillna("revisar")
print("\n--- FALTANTES Y SU CAUSA ---")
print(aud.to_string())
aud.to_csv("resultados/01_auditoria_faltantes.csv")

# 3.1b En el archivo final, estos vacios estructurales ya se rotularon como "No aplica"
cols_na = ["categoria_ocupacional", "sector", "grupo_ocupacional", "aporta_afp"]
na = pd.DataFrame({"No aplica": [int((df[c] == "No aplica").sum()) for c in cols_na]}, index=cols_na)
na["pct"] = (na["No aplica"] / len(df) * 100).round(1)
print("\n--- CATEGORIAS 'No aplica' (vacio estructural ya rotulado) ---\n", na.to_string())

# 3.2 Verificaciones de coherencia (cada una responde una duda concreta)
oc = df[df.ocupado == 1]
verif = {
    "Ocupados sin categoria ocupacional (vacio o 'No aplica')":
        int(oc.categoria_ocupacional.isna().sum() + (oc.categoria_ocupacional == "No aplica").sum()),
    "Ocupados sin ingreso laboral": int(oc.ingreso_laboral.isna().sum()),
    "  de ellos, familiares sin remuneracion":
        int(oc[oc.ingreso_laboral.isna()].familiar_sin_remuneracion.eq(1).sum()),
    "Menores de 14 anios marcados como trabajo infantil": int(df.flag_trabajo_infantil.sum()),
    "Horas semanales > 84 (deben ser 0: ya recortadas)": int((df.horas_semana > 84).sum()),
    "Filas recortadas a 84 h (flag_horas_extremas)": int(df.flag_horas_extremas.sum()),
    "Filas totalmente repetidas (deben ser 0)": int(df.duplicated().sum()),
    "Filas sin dato de pobreza o lugar de nacimiento (deben ser 0)":
        int(df.flag_sin_pobreza.sum() + df.flag_sin_lugar_nac.sum()),
    "Edad fuera de 0-100": int((~df.edad.between(0, 100)).sum()),
    "Factor de expansion <= 0": int((df.factor <= 0).sum()),
    "Ingreso laboral <= 0": int((df.ingreso_laboral <= 0).sum()),
    "Anios de estudio > edad": int((df.anios_estudio > df.edad).sum()),
}
print("\n--- VERIFICACIONES ---")
for k, v in verif.items():
    print(f"{k:<58}{v:>8,}")
# Valores extremos del ingreso (regla de Tukey: Q3 + 1,5*IQR)
q1, q3 = oc.ingreso_laboral.quantile([.25, .75])
lim = q3 + 1.5 * (q3 - q1)
print(f"Ingreso laboral: mediana {oc.ingreso_laboral.median():,.0f} Bs | "
      f"limite Tukey {lim:,.0f} Bs | "
      f"extremos {int((oc.ingreso_laboral > lim).sum()):,} "
      f"({(oc.ingreso_laboral > lim).mean()*100:.1f} % de los ocupados con ingreso)")

# %% ------------------------------------------------------------
# PASO 4: FUNCIONES DE ESTADISTICA PONDERADA
# ---------------------------------------------------------------
# La encuesta es una MUESTRA: cada persona representa 'factor' personas.
# Por eso las tasas se calculan ponderadas, no con un promedio simple.
def tasa_ic(x, w, z=1.96):
    """Proporcion ponderada + intervalo de confianza 95 % (Wilson).
    Usa el tamano efectivo n_ef = (suma w)^2 / suma(w^2) (aprox. de Kish),
    porque ponderar reduce la informacion equivalente de la muestra."""
    m = x.notna() & w.notna()
    x, w = x[m].astype(float), w[m]
    p = np.average(x, weights=w)
    n_ef = w.sum() ** 2 / (w ** 2).sum()
    den = 1 + z ** 2 / n_ef
    centro = (p + z ** 2 / (2 * n_ef)) / den
    mar = z * np.sqrt(p * (1 - p) / n_ef + z ** 2 / (4 * n_ef ** 2)) / den
    return p, centro - mar, centro + mar


def pm(x, w):
    """Media ponderada ignorando vacios."""
    m = x.notna() & w.notna()
    return np.average(x[m], weights=w[m]) if m.sum() else np.nan


def tabla_territorial(d, claves):
    """Tasas ponderadas por territorio (UPM, depto x area, etc.)."""
    def f(g):
        pet = g[g.edad >= 14]
        pea, ocu = pet[pet.pea == 1], pet[pet.ocupado == 1]
        con_ing = ocu[ocu.ingreso_laboral.notna()]
        return pd.Series({
            "n_personas": len(g), "n_pea": len(pea), "n_ocupados": len(ocu),
            "poblacion_expandida": g.factor.sum(),
            "tasa_desempleo": pm(pea.desocupado, pea.factor),
            "tasa_informalidad": pm(ocu.informal, ocu.factor),
            "pct_migrante_5a": pm(g.migrante_5a, g.factor),
            "pct_migrante_nacimiento": pm(g.migrante_nacimiento, g.factor),
            "pct_pobre": pm(g.pobre, g.factor),
            "ingreso_laboral_mediana": con_ing.ingreso_laboral.median(),
            "anios_estudio_media_pet": pm(pet.anios_estudio, pet.factor),
            "pct_sector_agro": pm(ocu.sector.str.startswith("Primario (agro)")
                                  .astype(float), ocu.factor) if len(ocu) else np.nan,
            "pct_cuenta_propia": pm(ocu.cuenta_propia, ocu.factor)})
    return d.groupby(claves).apply(f).reset_index()


# %% ------------------------------------------------------------
# PASO 5: TASAS NACIONALES PONDERADAS (tabla resumen con IC 95 %)
# ---------------------------------------------------------------
pet = df[df.edad >= 14]
pea = pet[pet.pea == 1]
ocu = pet[pet.ocupado == 1]
filas = []
for nombre, x, w, n in [
    ("Desempleo abierto (% de la PEA)", pea.desocupado, pea.factor, len(pea)),
    ("Informalidad (% de ocupados)", ocu.informal, ocu.factor, len(ocu)),
    ("Migrante reciente 5 anios (% poblacion)", df.migrante_5a, df.factor, df.migrante_5a.notna().sum()),
    ("Migrante de toda la vida (% poblacion)", df.migrante_nacimiento, df.factor, df.migrante_nacimiento.notna().sum()),
    ("Pobreza por ingresos (% poblacion)", df.pobre, df.factor, df.pobre.notna().sum()),
    ("Trabajo por cuenta propia (% ocupados)", ocu.cuenta_propia, ocu.factor, len(ocu))]:
    p, lo, hi = tasa_ic(x, w)
    filas.append([nombre, p * 100, lo * 100, hi * 100, n])
nacional = pd.DataFrame(filas, columns=["Indicador", "Tasa %", "IC95 inf", "IC95 sup", "n muestra"])
print("\n--- TASAS NACIONALES PONDERADAS ---")
print(nacional.round(1).to_string(index=False))
nacional.round(2).to_csv("resultados/02_tasas_nacionales.csv", index=False)

# %% ------------------------------------------------------------
# PASO 6: ESTADISTICA DESCRIPTIVA DE VARIABLES CLAVE
# ---------------------------------------------------------------
cuant = ["edad", "anios_estudio", "horas_semana", "ingreso_laboral", "ingreso_hogar_pc"]
desc = df[cuant].describe(percentiles=[.25, .5, .75]).T
desc["asimetria"] = df[cuant].skew()
desc["CV %"] = desc["std"] / desc["mean"] * 100       # coeficiente de variacion
print("\n--- DESCRIPTIVA (valores sin ponderar) ---")
print(desc.round(2).to_string())
desc.round(2).to_csv("resultados/03_descriptiva.csv")

# GRAFICO 1: distribuciones (el ingreso va en escala log por su asimetria)
fig, ax = plt.subplots(2, 2, figsize=(10, 6))
ax = ax.ravel()
ax[0].hist(pet.edad, bins=range(14, 100, 3), color=AZUL, edgecolor="white")
ax[0].set_title("Edad (poblacion de 14+ anios)")
ax[1].hist(pet.anios_estudio.dropna(), bins=range(0, 25), color=VERDE, edgecolor="white")
ax[1].set_title("Anios de estudio aprobados")
ax[2].hist(ocu.horas_semana.dropna(), bins=range(0, 100, 4), color=NARANJA, edgecolor="white")
ax[2].axvline(40, color=ROJO, ls="--", lw=1)
ax[2].text(41, ax[2].get_ylim()[1] * .9, "40 h", color=ROJO)
ax[2].set_title("Horas trabajadas por semana (ocupados)")
ax[3].hist(ocu.log_ingreso_laboral.dropna(), bins=40, color=MORADO, edgecolor="white")
med = ocu.ingreso_laboral.median()
ax[3].axvline(np.log(med), color=ROJO, ls="--", lw=1)
ax[3].set_title(f"Ingreso laboral en logaritmo (mediana {med:,.0f} Bs)")
for a in ax:
    a.set_ylabel("Personas (muestra)")
fig.suptitle("Figura 1. Distribuciones de las variables numericas", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.96)); _h40 = (ocu.horas_semana.dropna() > 40).mean() * 100
explicar(fig, 1,
    que="Cuatro histogramas. Cada barra cuenta cuántas personas de la muestra caen en ese rango: edad, años de estudio, horas trabajadas por semana e ingreso laboral (en logaritmo).",
    leer="Barra alta = mucha gente en ese rango; barra baja = poca. La línea roja del tercer panel marca la jornada de 40 horas y la del cuarto marca la mediana del ingreso. El ingreso va en logaritmo porque unos pocos sueldos muy altos estirarían el gráfico y no dejarían ver al resto.",
    concl=f"La mediana de edad de la población en edad de trabajar es {pet.edad.median():.0f} años. La mitad de los ocupados con ingreso gana menos de {med:,.0f} Bs al mes y el {_h40:.0f} % trabaja más de 40 horas por semana.")
plt.show()

# GRAFICO 2: brecha de ingresos (boxplots, escala log)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
ci = ocu.dropna(subset=["ingreso_laboral"])
orden = ci.groupby("categoria_ocupacional").ingreso_laboral.median().sort_values().index
orden = [o for o in orden if (ci.categoria_ocupacional == o).sum() >= 30]
ax[0].boxplot([ci[ci.categoria_ocupacional == o].ingreso_laboral for o in orden],
              vert=False, tick_labels=[o[:34] for o in orden], showfliers=False,
              patch_artist=True, boxprops=dict(facecolor="#CFE0F1", color=AZUL),
              medianprops=dict(color=ROJO))
ax[0].set_xscale("log"); ax[0].set_xlabel("Ingreso laboral mensual (Bs, escala log)")
ax[0].set_title("Por categoria ocupacional")
ax[1].boxplot([ci[ci.sexo == s].ingreso_laboral for s in ["Hombre", "Mujer"]],
              tick_labels=["Hombre", "Mujer"], showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="#F6DCC8", color=NARANJA), medianprops=dict(color=ROJO))
ax[1].set_yscale("log"); ax[1].set_ylabel("Bs (escala log)"); ax[1].set_title("Por sexo")
fig.suptitle("Figura 2. Brecha de ingresos laborales", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); _mm = ci.groupby("sexo").ingreso_laboral.median()
explicar(fig, 2,
    que="Boxplots (diagrama de cajas) que comparan cuánto ganan distintos grupos de ocupados. A la izquierda por categoría ocupacional y a la derecha por sexo.",
    leer="La caja encierra al 50 % central de las personas; la línea roja es la mediana (el valor del medio) y los bigotes muestran el rango normal. La escala es logarítmica: cada marca vale 10 veces la anterior. Cuanto más a la derecha (o más arriba) esté la caja, mayor es el ingreso.",
    concl=f"La categoría con mayor ingreso mediano es '{orden[-1]}' y la de menor ingreso es '{orden[0]}'. Por sexo, la mediana de las mujeres es {_mm['Mujer']:,.0f} Bs y la de los hombres {_mm['Hombre']:,.0f} Bs (una diferencia de {abs(1 - _mm['Mujer'] / _mm['Hombre']) * 100:.0f} %).")
plt.show()
print("Mediana de ingreso por sexo:\n", ci.groupby("sexo").ingreso_laboral.median())

# %% ------------------------------------------------------------
# PASO 7: ANALISIS EXPLORATORIO - INFORMALIDAD, DESEMPLEO Y MIGRACION
# ---------------------------------------------------------------
def barras_ic(ax, d, col, titulo, y="informal", orden=None, color=AZUL):
    """Barras horizontales de una tasa ponderada con su IC 95 %."""
    r = []
    for cat, g in d.groupby(col):
        if len(g) >= 30:
            p, lo, hi = tasa_ic(g[y], g.factor); r.append((cat, p * 100, lo * 100, hi * 100))
    r = pd.DataFrame(r, columns=["cat", "p", "lo", "hi"])
    r = r.set_index("cat").loc[orden] if orden else r.sort_values("p").set_index("cat")
    ax.barh([str(i)[:30] for i in r.index], r.p, color=color,
            xerr=[(r.p - r.lo).clip(lower=0), (r.hi - r.p).clip(lower=0)], error_kw=dict(ecolor=GRIS, capsize=2, lw=1))
    for i, (v, h) in enumerate(zip(r.p, r.hi)):
        ax.text(h + 1.2, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_title(titulo); ax.set_xlim(0, max(r.hi.max() * 1.2, 5))
    return r


# GRAFICO 3: informalidad segun cinco caracteristicas
orden_edu = ["Ninguno", "Primaria", "Secundaria", "Superior"]
orden_edad = ["14-17", "18-24", "25-34", "35-49", "50-64", "65+"]
oc_e = ocu.copy()
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
tab_inf = {}
tab_inf["educ"] = barras_ic(ax[0, 0], oc_e[oc_e.nivel_educ_grupo.isin(orden_edu)], "nivel_educ_grupo",
                            "Nivel educativo", orden=orden_edu)
tab_inf["edad"] = barras_ic(ax[0, 1], oc_e, "grupo_edad", "Grupo de edad", orden=orden_edad, color=VERDE)
tab_inf["sexo"] = barras_ic(ax[0, 2], oc_e, "sexo", "Sexo", color=NARANJA)
tab_inf["area"] = barras_ic(ax[1, 0], oc_e, "area", "Area", color=MORADO)
tab_inf["sector"] = barras_ic(ax[1, 1], oc_e, "sector", "Sector economico", color=AZUL)
tab_inf["tam"] = barras_ic(ax[1, 2], oc_e[oc_e.tamano_establecimiento != "No aplica / sin dato"],
                           "tamano_establecimiento", "Tamano del establecimiento",
                           orden=["1 persona", "2-5", "6-10", "11-49", "50 o más"], color=ROJO)
for a in ax.ravel():
    a.set_xlabel("% de ocupados informales")
fig.suptitle("Figura 3. Informalidad laboral segun caracteristicas (IC 95 %)", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.96)); _i = {k: v.p for k, v in tab_inf.items()}
explicar(fig, 3,
    que="Seis paneles de barras horizontales. Cada barra es el % de ocupados que son informales (según la definición del proyecto) dentro de un grupo: nivel educativo, edad, sexo, área, sector y tamaño del establecimiento.",
    leer="Barra larga = más informalidad. El bigote gris es el intervalo de confianza del 95 %: si los bigotes de dos barras no se tocan, la diferencia es real y no un azar de la muestra. El número a la derecha es el porcentaje exacto.",
    concl=f"Por nivel educativo la informalidad va de {_i['educ'].min():.0f} % ('{_i['educ'].idxmin()}') a {_i['educ'].max():.0f} % ('{_i['educ'].idxmax()}'). Por área, la más alta es '{_i['area'].idxmax()}' ({_i['area'].max():.0f} %) y la más baja '{_i['area'].idxmin()}' ({_i['area'].min():.0f} %). El sector más informal es '{_i['sector'].idxmax()}' ({_i['sector'].max():.0f} %).")
plt.show()
for k, v in tab_inf.items():
    print(f"\nInformalidad por {k}:\n", v.round(1).to_string())

# GRAFICO 4: desempleo por edad y sexo (hipotesis: los jovenes tienen mas)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
anch = 0.38
for i, (s, c) in enumerate([("Hombre", AZUL), ("Mujer", NARANJA)]):
    v = [tasa_ic(g.desocupado, g.factor)[0] * 100
         for _, g in pea[pea.sexo == s].groupby("grupo_edad")]
    ax[0].bar(np.arange(len(v)) + (i - .5) * anch, v, anch, label=s, color=c)
ax[0].set_xticks(range(len(orden_edad)))
ax[0].set_xticklabels(sorted(pea.grupo_edad.unique()))
ax[0].set_ylabel("Desempleo (% de la PEA)"); ax[0].set_title("Por grupo de edad y sexo"); ax[0].legend()
des_ur = pea.groupby("area").apply(lambda g: tasa_ic(g.desocupado, g.factor)[0] * 100)
ax[1].bar(des_ur.index, des_ur.values, color=[AZUL, VERDE], width=.5)
for i, v in enumerate(des_ur.values):
    ax[1].text(i, v + .1, f"{v:.1f}%", ha="center")
ax[1].set_title("Por area")
fig.suptitle("Figura 4. Desempleo abierto", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); _dg = pea.groupby("grupo_edad").apply(lambda g: tasa_ic(g.desocupado, g.factor)[0] * 100)
explicar(fig, 4,
    que="Barras con la tasa de desempleo abierto (% de la población económicamente activa que busca trabajo y no lo tiene). A la izquierda por grupo de edad y sexo; a la derecha por área.",
    leer="Cada barra es una tasa ponderada con el factor de expansión (cada persona encuestada representa a muchas). Azul = hombres, naranja = mujeres. Barra alta = más desempleo. Compara las barras dentro de un mismo grupo de edad.",
    concl=f"El desempleo es más alto en el grupo de edad {_dg.idxmax()} ({_dg.max():.1f} %) y más bajo en {_dg.idxmin()} ({_dg.min():.1f} %). Por área: {des_ur.idxmax()} {des_ur.max():.1f} % frente a {des_ur.idxmin()} {des_ur.min():.1f} %.")
plt.show()
print("Desempleo por grupo de edad (%):\n",
      pea.groupby("grupo_edad").apply(lambda g: tasa_ic(g.desocupado, g.factor)[0] * 100).round(1))

# GRAFICO 5: migrantes vs no migrantes (cada panel con su escala propia)
oc_m = ocu[ocu.migrante_5a.notna()]
comp = oc_m.groupby("migrante_5a").apply(lambda g: pd.Series({
    "Informalidad (%)": pm(g.informal, g.factor) * 100,
    "Ingreso mediano (Bs)": g.ingreso_laboral.median(),
    "Anios de estudio": pm(g.anios_estudio, g.factor),
    "n": len(g)}))
comp.index = ["No migrante", "Migrante reciente"]
print("\n--- MIGRANTES VS NO MIGRANTES (ocupados) ---\n", comp.round(1).to_string())
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
for a, c in zip(ax, comp.columns[:3]):
    a.bar(comp.index, comp[c], color=[GRIS, NARANJA], width=.55)
    for i, v in enumerate(comp[c]):
        a.text(i, v, f"{v:,.1f}", ha="center", va="bottom")
    a.set_title(c)
fig.suptitle("Figura 5. Migrantes recientes vs. no migrantes (ocupados)", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); _c = comp.loc
explicar(fig, 5,
    que="Tres paneles con dos barras cada uno: comparan a los ocupados que migraron en los últimos 5 años (naranja) con los que no (gris) en informalidad, ingreso mediano y años de estudio.",
    leer="Cada panel tiene su propia escala, por eso solo se comparan las dos barras dentro del mismo panel. El número sobre la barra es el valor exacto.",
    concl=f"Migrantes recientes vs. no migrantes: informalidad {_c['Migrante reciente','Informalidad (%)']:.0f} % vs. {_c['No migrante','Informalidad (%)']:.0f} %; ingreso mediano {_c['Migrante reciente','Ingreso mediano (Bs)']:,.0f} Bs vs. {_c['No migrante','Ingreso mediano (Bs)']:,.0f} Bs; años de estudio {_c['Migrante reciente','Anios de estudio']:.1f} vs. {_c['No migrante','Anios de estudio']:.1f}.")
plt.show()

# GRAFICO 6: motivos de migracion y corredores migratorios entre departamentos
mig = df[df.migrante_5a == 1]
mot = mig.motivo_migracion.value_counts(normalize=True) * 100
print("\nMotivos de migracion (% de migrantes recientes):\n", mot.round(1))
orden_d = sorted(df.depto.unique())
cor = df[df.migracion_entre_deptos_5a == 1]
corr_mat = (cor.groupby(["depto_residencia_hace_5a", "depto"]).factor.sum()
            .unstack(fill_value=0).reindex(index=orden_d, columns=orden_d, fill_value=0) / 1000)
fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.4]})
ax[0].barh(mot.index[::-1], mot.values[::-1], color=NARANJA)
for i, v in enumerate(mot.values[::-1]):
    ax[0].text(v + .5, i, f"{v:.0f}%", va="center")
ax[0].set_title("Motivo de la migracion (ultimos 5 anios)"); ax[0].set_xlabel("% de migrantes")
im = ax[1].imshow(corr_mat.values, cmap=CMAP_SEC)
ax[1].set_xticks(range(9)); ax[1].set_xticklabels(orden_d, rotation=40, ha="right")
ax[1].set_yticks(range(9)); ax[1].set_yticklabels(orden_d)
ax[1].set_xlabel("Departamento donde vive hoy (DESTINO)")
ax[1].set_ylabel("Departamento donde vivia hace 5 anios (ORIGEN)")
for i in range(9):
    for j in range(9):
        if corr_mat.values[i, j] > 0:
            ax[1].text(j, i, f"{corr_mat.values[i, j]:.0f}", ha="center", va="center",
                       fontsize=7, color="white" if corr_mat.values[i, j] > corr_mat.values.max() * .5 else "black")
ax[1].grid(False); plt.colorbar(im, ax=ax[1], label="Miles de personas (expandido)")
ax[1].set_title("Corredores migratorios entre departamentos")
fig.suptitle("Figura 6. Por que y hacia donde migran", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); _cor = corr_mat.stack(); _o, _d = _cor.idxmax()
_n = pd.DataFrame({"llegan": corr_mat.sum(axis=0), "salen": corr_mat.sum(axis=1)}); _n["saldo"] = _n.llegan - _n.salen
explicar(fig, 6,
    que="Izquierda: barras con los motivos por los que migraron las personas en los últimos 5 años. Derecha: mapa de calor de los corredores migratorios entre departamentos.",
    leer="En el mapa de calor cada FILA es el departamento donde vivía la persona hace 5 años (origen) y cada COLUMNA el departamento donde vive hoy (destino). El número de la celda son miles de personas que hicieron ese recorrido; más oscuro = más gente. Se lee 'de la fila hacia la columna'.",
    concl=f"El motivo más frecuente es '{mot.index[0]}' ({mot.iloc[0]:.0f} %). El corredor más grande va de {_o} a {_d} (≈{_cor.max():,.0f} mil personas). El departamento que más población gana es {_n.saldo.idxmax()} (saldo {_n.saldo.max():+,.0f} mil) y el que más pierde es {_n.saldo.idxmin()} ({_n.saldo.min():+,.0f} mil).")
plt.show()
flujo = corr_mat.stack().sort_values(ascending=False).head(5)
print("Cinco corredores mas grandes (miles de personas):\n", flujo.round(1))
neto = pd.DataFrame({"llegan": corr_mat.sum(axis=0), "salen": corr_mat.sum(axis=1)})
neto["saldo"] = neto.llegan - neto.salen
print("\nSaldo migratorio neto (miles):\n", neto.round(1).sort_values("saldo"))

# %% ------------------------------------------------------------
# PASO 8: ANALISIS GEOGRAFICO (requisito obligatorio de la rubrica)
# ---------------------------------------------------------------
# No tenemos shapefile (geopandas no esta instalado), asi que usamos 3 vistas:
#  (a) mapa de burbujas con centroides aproximados de cada departamento,
#  (b) mapas de calor departamento x area,
#  (c) dispersion de las UPM.
geo_da = tabla_territorial(df, ["depto", "area"])
geo_d = tabla_territorial(df, ["depto"])
geo_da.round(3).to_csv("resultados/04_territorial_depto_area.csv", index=False)
print("\n--- TASAS POR DEPARTAMENTO Y AREA ---")
print((geo_da.set_index(["depto", "area"])[["tasa_desempleo", "tasa_informalidad",
       "pct_migrante_5a", "pct_pobre", "n_pea"]] * [100, 100, 100, 100, 1]).round(1).to_string())

# (a) Burbujas: centroides APROXIMADOS (lat, lon) solo para ubicar los puntos
CENTROIDE = {"La Paz": (-15.5, -68.5), "Santa Cruz": (-17.8, -61.5),
             "Cochabamba": (-17.4, -65.8), "Potosí": (-20.5, -66.5),
             "Oruro": (-18.2, -67.5), "Tarija": (-21.5, -64.2),
             "Chuquisaca": (-20.2, -64.0), "Beni": (-13.8, -65.0),
             "Pando": (-11.3, -67.8)}
fig, ax = plt.subplots(1, 3, figsize=(16, 6))
for a, col, tit, cm in [(ax[0], "tasa_desempleo", "Desempleo (% PEA)", "YlOrRd"),
                        (ax[1], "tasa_informalidad", "Informalidad (% ocupados)", "Blues"),
                        (ax[2], "pct_migrante_5a", "Migrante reciente 5 anios (%)", "Purples")]:
    v = geo_d.set_index("depto")[col] * 100
    lat = [CENTROIDE[d][0] for d in v.index]; lon = [CENTROIDE[d][1] for d in v.index]
    sc = a.scatter(lon, lat, s=geo_d.set_index("depto").loc[v.index, "poblacion_expandida"] / 4500,
                   c=v.values, cmap=cm, edgecolor="black", alpha=.8)
    for d, x, y_, val in zip(v.index, lon, lat, v.values):
        a.annotate(f"{d} {val:.1f}%", (x, y_ - 1.25), ha="center", va="center", fontsize=7.5,
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.8))
    a.set_title(tit); a.set_xlim(-70.5, -58.5); a.set_ylim(-23, -9.5); a.set_aspect("equal")
    a.set_xlabel("Longitud"); a.set_ylabel("Latitud"); plt.colorbar(sc, ax=a, shrink=.7)
fig.suptitle("Figura 7. Mapa de burbujas por departamento (tamano = poblacion; "
             "ubicacion aproximada)", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); _gd = geo_d.set_index("depto")
explicar(fig, 7,
    que="Tres mapas de burbujas de Bolivia: desempleo, informalidad y migración reciente por departamento. No es un mapa oficial: cada burbuja está en una posición aproximada.",
    leer="El tamaño de la burbuja es la población del departamento y el color es el valor del indicador (más oscuro = más alto). La barra de color de cada mapa indica la escala.",
    concl=f"Desempleo más alto: {_gd.tasa_desempleo.idxmax()} ({_gd.tasa_desempleo.max() * 100:.1f} %). Informalidad más alta: {_gd.tasa_informalidad.idxmax()} ({_gd.tasa_informalidad.max() * 100:.1f} %). Mayor % de migrantes recientes: {_gd.pct_migrante_5a.idxmax()} ({_gd.pct_migrante_5a.max() * 100:.1f} %).")
plt.show()

# (b) Mapas de calor departamento x area
fig, ax = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
for a, col, tit, cm in [(ax[0], "tasa_desempleo", "Desempleo %", "YlOrRd"),
                        (ax[1], "tasa_informalidad", "Informalidad %", "Blues"),
                        (ax[2], "pct_migrante_5a", "Migrante 5 anios %", "Purples"),
                        (ax[3], "pct_pobre", "Pobreza %", "Greens")]:
    m = (geo_da.pivot(index="depto", columns="area", values=col) * 100)[["Urbana", "Rural"]]
    im = a.imshow(m.values, cmap=cm, aspect="auto")
    a.set_xticks([0, 1]); a.set_xticklabels(["Urbana", "Rural"])
    a.set_yticks(range(len(m))); a.set_yticklabels(m.index)
    for i in range(m.shape[0]):
        for j in range(2):
            val = m.values[i, j]
            a.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8,
                   color="white" if val > np.nanpercentile(m.values, 70) else "black")
    a.set_title(tit); a.grid(False)
fig.suptitle("Figura 8. Mapas de calor: departamento x area", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); _r = geo_da.loc[geo_da.tasa_informalidad.idxmax()]; _p = geo_da.loc[geo_da.pct_pobre.idxmax()]
explicar(fig, 8,
    que="Cuatro tablas de colores (mapas de calor) que cruzan departamento (filas) con área urbana o rural (columnas) para desempleo, informalidad, migración reciente y pobreza.",
    leer="Cada casilla muestra el porcentaje y su color: más intenso = valor más alto. Sirve para ver si un problema se concentra en la ciudad o en el campo y en qué departamento. Las celdas con muy pocas personas encuestadas hay que leerlas con cautela.",
    concl=f"La informalidad más alta está en {_r['depto']} ({_r['area']}) con {_r['tasa_informalidad'] * 100:.1f} % y la pobreza más alta en {_p['depto']} ({_p['area']}) con {_p['pct_pobre'] * 100:.1f} %.")
plt.show()

# %% ------------------------------------------------------------
# PASO 9: TABLA TERRITORIAL POR UPM Y CORRELACIONES
# ---------------------------------------------------------------
upm = tabla_territorial(df, ["upm"])
upm = upm.merge(df.groupby("upm").agg(depto=("depto", "first"), area=("area", "first")).reset_index(), on="upm")
upm["flag_muestra_pequena"] = ((upm.n_pea < 15) | (upm.n_ocupados < 15)).astype(int)
upm["log_ing"] = np.log1p(upm.ingreso_laboral_mediana)
print("\nUPM totales:", len(upm), "| con muestra pequena (<15 PEA u ocupados):",
      int(upm.flag_muestra_pequena.sum()), "| UPM para el analisis principal:",
      int((upm.flag_muestra_pequena == 0).sum()))
upm.to_csv("resultados/05_territorial_UPM.csv", index=False)

VARS = ["tasa_desempleo", "tasa_informalidad", "pct_migrante_5a", "pct_migrante_nacimiento",
        "log_ing", "anios_estudio_media_pet", "pct_pobre", "pct_sector_agro", "pct_cuenta_propia"]
ETQ = {"tasa_desempleo": "Desempleo", "tasa_informalidad": "Informalidad",
       "pct_migrante_5a": "Migrante 5a", "pct_migrante_nacimiento": "Migrante nac.",
       "log_ing": "Log ingreso", "anios_estudio_media_pet": "Anios estudio",
       "pct_pobre": "Pobreza", "pct_sector_agro": "Sector agro",
       "pct_cuenta_propia": "Cuenta propia"}
upm_p = upm[upm.flag_muestra_pequena == 0].dropna(subset=VARS).reset_index(drop=True)

# Correlacion de Spearman (no exige normalidad; sirve para relaciones monotonas)
cor_s = upm_p[VARS].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.6, 6.4))
im = ax.imshow(cor_s, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(VARS))); ax.set_xticklabels([ETQ[v] for v in VARS], rotation=40, ha="right")
ax.set_yticks(range(len(VARS))); ax.set_yticklabels([ETQ[v] for v in VARS])
for i in range(len(VARS)):
    for j in range(len(VARS)):
        ax.text(j, i, f"{cor_s.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(cor_s.iloc[i, j]) > .6 else "black")
ax.grid(False); plt.colorbar(im, shrink=.8, label="rho de Spearman")
ax.set_title("Figura 9. Correlacion de Spearman entre tasas por UPM")
fig.tight_layout(rect=(0, 0.03, 1, 1)); _pr = cor_s.where(np.triu(np.ones(cor_s.shape), 1).astype(bool)).stack()
_pr = _pr.reindex(_pr.abs().sort_values(ascending=False).index)
explicar(fig, 9,
    que="Matriz de correlación de Spearman entre 9 indicadores calculados por UPM (zona censal): mide si dos indicadores suben o bajan juntos.",
    leer="Cada cuadro es la relación entre la variable de la fila y la de la columna. Rojo (+1) = cuando una sube, la otra también; azul (−1) = cuando una sube, la otra baja; blanco (0) = sin relación. Ojo: correlación no es causa.",
    concl=f"La relación más fuerte es entre '{ETQ[_pr.index[0][0]]}' y '{ETQ[_pr.index[0][1]]}' (rho = {_pr.iloc[0]:.2f}), seguida de '{ETQ[_pr.index[1][0]]}' y '{ETQ[_pr.index[1][1]]}' (rho = {_pr.iloc[1]:.2f}).")
plt.show()
pares = cor_s.where(np.triu(np.ones(cor_s.shape), 1).astype(bool)).stack()
print("Correlaciones mas fuertes (|rho|):\n", pares.reindex(pares.abs().sort_values(ascending=False).index).head(8).round(2))

# Dispersion de las UPM: desempleo vs informalidad
fig, ax = plt.subplots(figsize=(8, 5.4))
for i, d in enumerate(orden_d):
    g = upm_p[upm_p.depto == d]
    ax.scatter(g.tasa_informalidad * 100, g.tasa_desempleo * 100, s=14, alpha=.6,
               color=COL9[i], label=d)
ax.set_xlabel("Informalidad (% de ocupados)"); ax.set_ylabel("Desempleo (% de la PEA)")
ax.set_title("Figura 10. UPM: desempleo vs. informalidad (cada punto = 1 UPM)")
ax.legend(ncol=3, fontsize=7); fig.tight_layout(rect=(0, 0.03, 1, 1)); _rho = upm_p[["tasa_informalidad", "tasa_desempleo"]].corr(method="spearman").iloc[0, 1]
_fz = "débil" if abs(_rho) < .3 else "moderada" if abs(_rho) < .6 else "fuerte"
explicar(fig, 10,
    que="Gráfico de dispersión: cada punto es una UPM (zona censal) ubicada según su informalidad (eje horizontal) y su desempleo (eje vertical).",
    leer="Si los puntos forman una línea que sube, las zonas con más informalidad también tienen más desempleo; si forman una nube sin forma, no hay relación clara. Cada color es un departamento.",
    concl=f"La relación entre informalidad y desempleo en las UPM es {_fz} ({'positiva' if _rho > 0 else 'negativa'}, rho = {_rho:.2f}).")
plt.show()

# %% ------------------------------------------------------------
# PASO 10: MODELADO P1 - CLUSTERING DE PERFILES TERRITORIALES (NO SUPERVISADO)
# ---------------------------------------------------------------
# Pregunta P1: que grupos de territorios (UPM) comparten un mismo perfil?
X = StandardScaler().fit_transform(upm_p[VARS])     # K-Means usa distancias -> estandarizar

# 10.1 Elegir k con tres criterios: codo (inercia), silueta y Davies-Bouldin
res_k = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
    res_k.append([k, km.inertia_, silhouette_score(X, km.labels_), davies_bouldin_score(X, km.labels_)])
res_k = pd.DataFrame(res_k, columns=["k", "inercia", "silueta", "davies_bouldin"])
print("\n--- ELECCION DE k (K-Means) ---\n", res_k.round(3).to_string(index=False))
# k=2 casi siempre separa solo urbano/rural; para PERFILES elegimos el mejor k entre 3 y 6
K_FINAL = int(res_k[res_k.k.between(3, 6)].sort_values("silueta", ascending=False).k.iloc[0])
print("k elegido (mejor silueta entre 3 y 6):", K_FINAL)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, c, t, col in [(ax[0], "inercia", "Codo (inercia, menor = mejor)", AZUL),
                     (ax[1], "silueta", "Silueta (mayor = mejor)", VERDE),
                     (ax[2], "davies_bouldin", "Davies-Bouldin (menor = mejor)", ROJO)]:
    a.plot(res_k.k, res_k[c], marker="o", color=col)
    a.axvline(K_FINAL, color=GRIS, ls="--", lw=1); a.set_title(t); a.set_xlabel("k")
fig.suptitle("Figura 11. Seleccion del numero de clusteres", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); explicar(fig, 11,
    que="Tres curvas para decidir cuántos grupos (clústeres, k) formar con K-Means, el algoritmo que agrupa UPM parecidas.",
    leer="Codo: se busca el punto donde la curva deja de bajar rápido. Silueta: cuanto más alta, más separados están los grupos. Davies-Bouldin: cuanto más baja, mejor. La línea punteada marca el k elegido.",
    concl=f"Se eligió k = {K_FINAL}: tiene la mejor silueta entre 3 y 6 grupos (silueta = {res_k.set_index('k').loc[K_FINAL, 'silueta']:.2f}). Se limita a 3-6 para obtener perfiles interpretables.")
plt.show()

# 10.2 Comparar TRES algoritmos con el mismo k
modelos_cl = {
    "K-Means": KMeans(n_clusters=K_FINAL, n_init=20, random_state=SEED),
    "Jerarquico (Ward)": AgglomerativeClustering(n_clusters=K_FINAL, linkage="ward"),
    "Mezcla gaussiana (GMM)": GaussianMixture(n_components=K_FINAL, n_init=5, random_state=SEED)}
etiq = {}
fila = []
for nom, m in modelos_cl.items():
    lab = m.fit_predict(X); etiq[nom] = lab
    fila.append([nom, silhouette_score(X, lab), davies_bouldin_score(X, lab),
                 pd.Series(lab).value_counts().min()])
comp_cl = pd.DataFrame(fila, columns=["Algoritmo", "Silueta", "Davies-Bouldin", "UPM en el cluster mas chico"])
comp_cl["ARI vs K-Means"] = [adjusted_rand_score(etiq["K-Means"], etiq[n]) for n in comp_cl.Algoritmo]
print("\n--- COMPARACION DE ALGORITMOS ---\n", comp_cl.round(3).to_string(index=False))
comp_cl.round(3).to_csv("resultados/06_comparacion_clustering.csv", index=False)

# 10.3 Estabilidad: (a) otras semillas  (b) incluyendo las UPM pequenas
ari_sem = [adjusted_rand_score(etiq["K-Means"],
           KMeans(n_clusters=K_FINAL, n_init=1, random_state=s).fit_predict(X)) for s in range(10)]
todas = upm.dropna(subset=VARS).reset_index(drop=True)
sc_all = StandardScaler().fit(upm_p[VARS])
lab_all = KMeans(n_clusters=K_FINAL, n_init=20, random_state=SEED).fit_predict(sc_all.transform(todas[VARS]))
comunes = todas.upm.isin(upm_p.upm)
ari_sens = adjusted_rand_score(
    etiq["K-Means"], pd.Series(lab_all, index=todas.upm)[upm_p.upm].values)
print(f"\nEstabilidad: ARI medio entre 10 semillas = {np.mean(ari_sem):.3f} "
      f"(min {np.min(ari_sem):.3f}) | ARI con/sin UPM pequenas = {ari_sens:.3f}")

# 10.4 Perfilar los clusteres (modelo final = K-Means)
upm_p["cluster"] = etiq["K-Means"]
perfil = upm_p.groupby("cluster")[VARS + ["poblacion_expandida"]].agg(
    {**{v: "mean" for v in VARS}, "poblacion_expandida": "sum"})
perfil.insert(0, "n_UPM", upm_p.groupby("cluster").size())
perfil["pct_urbana"] = upm_p.groupby("cluster").apply(lambda g: (g.area == "Urbana").mean() * 100)
z = (perfil[VARS] - upm_p[VARS].mean()) / upm_p[VARS].std()


def nombrar(fila_z):
    """Nombre sugerido segun las variables mas altas/bajas (revisalo y mejoralo)."""
    top = fila_z.abs().sort_values(ascending=False).index[:2]
    return " | ".join(f"{'alto' if fila_z[v] > 0 else 'bajo'} {ETQ[v].lower()}" for v in top)


perfil["nombre_sugerido"] = z.apply(nombrar, axis=1)
print("\n--- PERFIL DE CADA CLUSTER (promedios por UPM) ---")
pp = perfil.copy()
for v in ["tasa_desempleo", "tasa_informalidad", "pct_migrante_5a", "pct_migrante_nacimiento",
          "pct_pobre", "pct_sector_agro", "pct_cuenta_propia"]:
    pp[v] = pp[v] * 100
pp["log_ing"] = np.expm1(pp["log_ing"])
pp["poblacion_expandida"] = pp.poblacion_expandida / 1000
print(pp.round(1).to_string())
pp.round(2).to_csv("resultados/07_perfil_clusteres.csv")
comp_dep = pd.crosstab(upm_p.depto, upm_p.cluster, normalize="columns") * 100
print("\nComposicion por departamento (% de las UPM de cada cluster):\n", comp_dep.round(0))

# GRAFICO: PCA 2D + perfil (heatmap de z) + composicion por departamento
pca = PCA(n_components=2, random_state=SEED).fit(X); P = pca.transform(X)
fig, ax = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1.1, 1.2, 1]})
for c in range(K_FINAL):
    m = upm_p.cluster == c
    ax[0].scatter(P[m, 0], P[m, 1], s=12, alpha=.65, color=COLORES[c], label=f"Cluster {c} (n={m.sum()})")
ax[0].set_xlabel(f"CP1 ({pca.explained_variance_ratio_[0]*100:.0f} % de la varianza)")
ax[0].set_ylabel(f"CP2 ({pca.explained_variance_ratio_[1]*100:.0f} % de la varianza)")
ax[0].legend(fontsize=7); ax[0].set_title("Proyeccion PCA")
im = ax[1].imshow(z.T.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax[1].set_xticks(range(K_FINAL)); ax[1].set_xticklabels([f"C{c}" for c in range(K_FINAL)])
ax[1].set_yticks(range(len(VARS))); ax[1].set_yticklabels([ETQ[v] for v in VARS])
for i in range(len(VARS)):
    for j in range(K_FINAL):
        ax[1].text(j, i, f"{z.T.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
ax[1].grid(False); ax[1].set_title("Perfil (desviaciones vs. promedio)")
plt.colorbar(im, ax=ax[1], shrink=.8)
base = np.zeros(K_FINAL)
for i, d in enumerate(comp_dep.index):
    ax[2].bar(range(K_FINAL), comp_dep.loc[d].values, bottom=base, color=COL9[i], label=d)
    base += comp_dep.loc[d].values
ax[2].set_xticks(range(K_FINAL)); ax[2].set_xticklabels([f"C{c}" for c in range(K_FINAL)])
ax[2].set_ylabel("% de las UPM del cluster"); ax[2].set_title("Departamentos por cluster")
ax[2].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.suptitle("Figura 12. Perfiles territoriales (K-Means)", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); _desc = " | ".join(f"C{c}: {perfil.nombre_sugerido[c]} ({perfil.n_UPM[c]} UPM)" for c in perfil.index)
explicar(fig, 12,
    que="Tres vistas de los grupos de UPM que encontró K-Means: dónde caen los puntos (PCA), en qué se diferencia cada grupo (mapa de colores) y de qué departamentos viene cada uno.",
    leer="Izquierda: cada punto es una UPM aplastada a 2 dimensiones (PCA); puntos cercanos = UPM parecidas. Centro: rojo = el grupo está por encima del promedio en esa variable, azul = por debajo (en desviaciones estándar). Derecha: la composición por departamento de cada grupo.",
    concl=f"Perfiles: {_desc}.")
plt.show()

# %% ------------------------------------------------------------
# PASO 11: MODELADO P2 - CLASIFICACION DE LA INFORMALIDAD (SUPERVISADO)
# ---------------------------------------------------------------
# Funciones reutilizables para los 3 problemas de clasificacion (P2, desempleo, migracion)
def armar_pre(num, cat, escalar=True):
    """ColumnTransformer: numericas (mediana [+ escala]) + categoricas (One-Hot)."""
    pasos = [("imp", SimpleImputer(strategy="median"))] + ([("esc", StandardScaler())] if escalar else [])
    return ColumnTransformer([
        ("num", Pipeline(pasos), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                              sparse_output=False), cat)])


def metricas_clf(y, p, w=None, umbral=0.5):
    """Metricas para la clase MINORITARIA (la que importa en problemas desbalanceados)."""
    prev = np.mean(y)
    yy, pp_ = (y, p) if prev <= 0.5 else (1 - y, 1 - p)          # clase minoritaria = positiva
    pred = (pp_ >= umbral).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p),
            "ROC-AUC pond.": roc_auc_score(y, p, sample_weight=w) if w is not None else np.nan,
            "PR-AUC (minoritaria)": average_precision_score(yy, pp_),
            "F1 (minoritaria)": f1_score(yy, pred),
            "Recall (minoritaria)": recall_score(yy, pred),
            "Precision (minoritaria)": precision_score(yy, pred, zero_division=0),
            "Exactitud balanceada": balanced_accuracy_score(yy, pred),
            "Exactitud simple": accuracy_score(yy, pred)}


def corregir_prior(p, prev):
    """class_weight='balanced' entrena como si hubiera 50 % de cada clase y por eso
    SUBESTIMA/SOBREESTIMA probabilidades. Esta correccion de prior (odds x prev/(1-prev))
    devuelve probabilidades en la escala real. No cambia el ranking ni el ROC-AUC."""
    o = p / (1 - p + 1e-12) * prev / (1 - prev)
    return o / (1 + o)


def entrenar_clasificacion(d, y_col, num, cat, grupo="hogar_id", titulo=""):
    """Divide por hogar (80/20), ajusta 3 modelos con GridSearch + CV agrupada y evalua."""
    X, y = d[num + cat], d[y_col].astype(int).values
    g = d[grupo].values
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups=g))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y[tr], y[te], g[tr]
    wte = d.factor.values[te]
    prev = y.mean(); minor = min(prev, 1 - prev)
    print(f"\n=== {titulo} ===\nTrain {len(tr):,} | Test {len(te):,} | prevalencia de la clase positiva = {prev*100:.1f} %")
    cands = {
        "Regresion logistica": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                                {"C": [0.1, 1, 10]}, True),
        "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                 random_state=SEED, n_jobs=-1),
                          {"max_depth": [8, 14], "min_samples_leaf": [5, 20]}, False),
        "Gradient Boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
                              {"learning_rate": [0.05, 0.1], "max_depth": [3, 6]}, False)}
    pos_label = 1 if prev <= 0.5 else 0
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "bal_acc": "balanced_accuracy",
               "recall_min": make_scorer(recall_score, pos_label=pos_label)}
    salida, modelos, probs = [], {}, {}
    for nom, (mod, grid, esc) in cands.items():
        pipe = Pipeline([("pre", armar_pre(num, cat, esc)), ("mod", mod)])
        gs = GridSearchCV(pipe, {f"mod__{k}": v for k, v in grid.items()}, scoring=scoring,
                          refit="roc_auc", cv=GroupKFold(n_splits=5), n_jobs=-1)
        gs.fit(Xtr, ytr, groups=gtr)
        b = gs.best_index_; cvr = gs.cv_results_
        p = gs.predict_proba(Xte)[:, 1]
        m = metricas_clf(yte, p, wte)
        salida.append({"Modelo": nom,
                       "Mejores hiperparametros": {k.replace("mod__", ""): v for k, v in gs.best_params_.items()},
                       "CV ROC-AUC": f"{cvr['mean_test_roc_auc'][b]:.3f} ± {cvr['std_test_roc_auc'][b]:.3f}",
                       "CV PR-AUC": f"{cvr['mean_test_pr_auc'][b]:.3f} ± {cvr['std_test_pr_auc'][b]:.3f}",
                       "CV recall min.": f"{cvr['mean_test_recall_min'][b]:.3f} ± {cvr['std_test_recall_min'][b]:.3f}",
                       **{f"Test {k}": v for k, v in m.items()}})
        modelos[nom], probs[nom] = gs.best_estimator_, p
    # Linea base ingenua: predecir siempre la clase mayoritaria
    base = {"Modelo": "Linea base (clase mayoritaria)", "Test ROC-AUC": 0.5,
            "Test PR-AUC (minoritaria)": minor, "Test Exactitud simple": 1 - minor,
            "Test Exactitud balanceada": 0.5, "Test Recall (minoritaria)": 0.0}
    tabla = pd.concat([pd.DataFrame(salida), pd.DataFrame([base])], ignore_index=True)
    mejor = tabla.iloc[:3].sort_values("Test ROC-AUC", ascending=False).Modelo.iloc[0]
    print(tabla.drop(columns=["Mejores hiperparametros"]).round(3).T.to_string())
    print("Mejores hiperparametros:", {r["Modelo"]: r["Mejores hiperparametros"] for r in salida})
    print("Mejor modelo en prueba:", mejor)
    return dict(tabla=tabla, modelos=modelos, probs=probs, mejor=mejor, Xte=Xte, yte=yte,
                te=te, tr=tr, Xtr=Xtr, ytr=ytr, wte=wte, num=num, cat=cat, minor=minor, prev=prev)


NUM_P = ["edad", "anios_estudio", "mujer", "rural", "indigena", "migrante_5a", "migrante_nacimiento"]
CAT_P = ["depto", "nivel_educ_grupo"]
NUM_T = ["horas_semana"]
CAT_T = ["sector", "grupo_ocupacional"]          # caracteristicas del trabajo SIN el tamano
CAT_TAM = ["tamano_establecimiento"]             # casi equivale a "cuenta propia" (1 persona)
# NO se usan categoria_ocupacional, aporta_afp(_bin), cuenta_propia, familiar_sin_remuneracion,
# ni ingresos: definen o son consecuencia de 'informal' (fuga de informacion / data leakage).

d2 = df[(df.ocupado == 1) & (df.edad >= 14)].copy()
d2["informal"] = d2.informal.astype(int)
# 11.1 Tres escenarios de variables (analisis por bloques):
#   A: solo persona y territorio   B: A + trabajo (sector, ocupacion, horas)   [MODELO PRINCIPAL]
#   C: B + tamano del establecimiento  (cota superior: 1 persona ~ cuenta propia ~ informal)
R_A = entrenar_clasificacion(d2, "informal", NUM_P, CAT_P, titulo="P2-A: informalidad (persona + territorio)")
R_B = entrenar_clasificacion(d2, "informal", NUM_P + NUM_T, CAT_P + CAT_T,
                             titulo="P2-B: informalidad (A + trabajo)  <- modelo principal")
R_C = entrenar_clasificacion(d2, "informal", NUM_P + NUM_T, CAT_P + CAT_T + CAT_TAM,
                             titulo="P2-C: informalidad (B + tamano del establecimiento)")
for nom, r_ in [("A", R_A), ("B", R_B), ("C", R_C)]:
    r_["tabla"].to_csv(f"resultados/08_modelos_informalidad_{nom}.csv", index=False)

# %% ------------------------------------------------------------
# PASO 12: EVALUACION DETALLADA DEL MEJOR MODELO DE INFORMALIDAD
# ---------------------------------------------------------------
R = R_B
mejor = R["mejor"]; modelo = R["modelos"][mejor]
yte, wte, Xte = R["yte"], R["wte"], R["Xte"]
p_best = R["probs"][mejor]

# 12.1 Curvas ROC, Precision-Recall y calibracion
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for i, (nom, p) in enumerate(R["probs"].items()):
    fpr, tpr, _ = roc_curve(yte, p)
    ax[0].plot(fpr, tpr, color=COLORES[i], label=f"{nom} (AUC {roc_auc_score(yte, p):.3f})")
    yy, pp_ = (yte, p) if R["prev"] <= 0.5 else (1 - yte, 1 - p)
    pr, rc, _ = precision_recall_curve(yy, pp_)
    ax[1].plot(rc, pr, color=COLORES[i], label=f"{nom} (AP {average_precision_score(yy, pp_):.3f})")
ax[0].plot([0, 1], [0, 1], ls="--", color=GRIS); ax[0].set_xlabel("Tasa de falsos positivos")
ax[0].set_ylabel("Tasa de verdaderos positivos"); ax[0].set_title("Curva ROC"); ax[0].legend(fontsize=7)
ax[1].axhline(R["minor"], ls="--", color=GRIS, label="Linea base"); ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision"); ax[1].set_title("Curva Precision-Recall (clase minoritaria = formal)")
ax[1].legend(fontsize=7)
for i, (nom, p) in enumerate(R["probs"].items()):
    fr, mp = calibration_curve(yte, corregir_prior(p, R["prev"]), n_bins=10, strategy="quantile")
    ax[2].plot(mp, fr, marker="o", ms=3, color=COLORES[i], label=nom)
ax[2].plot([0, 1], [0, 1], ls="--", color=GRIS, label="Calibracion perfecta")
ax[2].set_xlabel("Probabilidad predicha (con correccion de prior)"); ax[2].set_ylabel("Proporcion real")
ax[2].set_title("Calibracion"); ax[2].legend(fontsize=7)
fig.suptitle("Figura 13. Evaluacion en el conjunto de prueba (P2-B)", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); explicar(fig, 13,
    que="Tres gráficos para evaluar los modelos que predicen informalidad, usando datos de prueba que el modelo nunca vio: curva ROC, curva Precisión-Recall y curva de calibración.",
    leer="ROC: mientras más pegada a la esquina superior izquierda, mejor; la diagonal es adivinar al azar. Precisión-Recall: mide qué tan bien se encuentra la clase poco frecuente (formales); la línea gris es el azar. Calibración: si los puntos siguen la diagonal, cuando el modelo dice '70 %' realmente el 70 % es informal.",
    concl=f"El mejor modelo es {mejor} con ROC-AUC = {roc_auc_score(yte, p_best):.3f} (0,5 = azar, 1 = perfecto).")
plt.show()

# 12.2 Matriz de confusion del mejor modelo
pred = (p_best >= 0.5).astype(int)
cm = confusion_matrix(yte, pred)
print(f"\nMatriz de confusion ({mejor}) [filas = real, columnas = predicho; 0 = formal, 1 = informal]\n", cm)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.imshow(cm, cmap=CMAP_SEC); ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum() * 100:.0f} % de la fila)", ha="center",
                va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Formal", "Informal"]); ax.set_yticks([0, 1])
ax.set_yticklabels(["Formal", "Informal"]); ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
ax.set_title("Figura 14. Matriz de confusion"); fig.tight_layout(); _vp = cm[1, 1] / cm[1].sum() * 100; _vn = cm[0, 0] / cm[0].sum() * 100
explicar(fig, 14,
    que="Matriz de confusión: cuenta los aciertos y errores del mejor modelo al decidir si una persona es formal o informal.",
    leer="Las filas son la realidad y las columnas lo que predijo el modelo. La diagonal (arriba-izquierda y abajo-derecha) son los aciertos; las otras dos casillas son errores. El % es respecto al total de cada fila.",
    concl=f"El modelo identifica bien al {_vp:.0f} % de los informales y al {_vn:.0f} % de los formales. Errores: {cm[0, 1]:,} formales marcados como informales y {cm[1, 0]:,} informales marcados como formales.")
plt.show()

# 12.3 Variables mas influyentes: importancia por permutacion (en las columnas originales)
imp = permutation_importance(modelo, Xte, yte, scoring="roc_auc", n_repeats=8,
                             random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({"variable": Xte.columns, "caida_AUC": imp.importances_mean,
                    "sd": imp.importances_std}).sort_values("caida_AUC")
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
top = imp.tail(12)
ax[0].barh(top.variable, top.caida_AUC, xerr=top.sd, color=AZUL, error_kw=dict(ecolor=GRIS, lw=1))
ax[0].set_xlabel("Caida del ROC-AUC al desordenar la variable"); ax[0].set_title(f"Importancia por permutacion ({mejor})")
# Odds ratios de la regresion logistica (numericas estandarizadas: OR por +1 desv. estandar).
# Se dibujan en escala LOGARITMICA: OR = 0,5 y OR = 2 quedan a la misma distancia de 1.
lg = R["modelos"]["Regresion logistica"]
nombres = lg.named_steps["pre"].get_feature_names_out()
orr = pd.Series(np.exp(lg.named_steps["mod"].coef_[0]),
                index=[n.split("__")[1].replace("grupo_ocupacional_", "ocup: ").replace("sector_", "sector: ")
                       .replace("nivel_educ_grupo_", "educ: ")[:34] for n in nombres])
orr = pd.concat([orr.sort_values().head(7), orr.sort_values().tail(7)])
ax[1].barh(orr.index, np.log(orr.values), color=[VERDE if v < 1 else ROJO for v in orr.values])
tk = [0.05, 0.2, 0.5, 1, 2, 5, 20, 50]
ax[1].set_xticks(np.log(tk)); ax[1].set_xticklabels(tk)
ax[1].axvline(0, color="black", lw=1); ax[1].set_xlabel("Odds ratio de ser informal (escala log; 1 = sin efecto)")
ax[1].set_title("Regresion logistica: rojo = mas odds de informalidad")
fig.suptitle("Figura 15. Que variables explican la informalidad", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); explicar(fig, 15,
    que="Dos gráficos que responden '¿qué variables explican la informalidad?': importancia por permutación (izquierda) y odds ratios de la regresión logística (derecha).",
    leer="Izquierda: se desordena una variable a la vez y se mide cuánto empeora el modelo; barra larga = el modelo depende más de ella. Derecha: el odds ratio (OR) indica cuántas veces cambian las probabilidades de ser informal: 1 = sin efecto, 2 = el doble, 0,5 = la mitad. Rojo aumenta la informalidad y verde la reduce.",
    concl=f"La variable que más pesa es '{imp.iloc[-1]['variable']}' (al desordenarla el AUC cae {imp.iloc[-1]['caida_AUC']:.3f}). Mayor odds de informalidad: '{orr.idxmax()}' (OR = {orr.max():.1f}); menor: '{orr.idxmin()}' (OR = {orr.min():.2f}).")
plt.show()
print("\nImportancia por permutacion (caida de AUC):\n", imp.sort_values("caida_AUC", ascending=False).round(4).to_string(index=False))
print("\nOdds ratios (extremos):\n", orr.round(2).to_string())

# 12.4 Analisis de errores y sesgos por grupo (justicia algoritmica)
ev = Xte.copy()
ev["y"], ev["p"], ev["pred"] = yte, p_best, pred
ev["sexo"] = np.where(ev.mujer == 1, "Mujer", "Hombre")
ev["area"] = np.where(ev.rural == 1, "Rural", "Urbana")
ev["indigena_"] = np.where(ev.indigena == 1, "Indigena", "No indigena")
ev["edad_g"] = pd.cut(ev.edad, [13, 24, 49, 64, 120], labels=["14-24", "25-49", "50-64", "65+"])
filas = []
for col in ["sexo", "area", "indigena_", "edad_g", "depto"]:
    for gname, g in ev.groupby(col, observed=True):
        if len(g) >= 40 and g.y.nunique() == 2:
            fn = ((g.y == 1) & (g.pred == 0)).sum() / max((g.y == 1).sum(), 1)   # informal clasificado formal
            fp = ((g.y == 0) & (g.pred == 1)).sum() / max((g.y == 0).sum(), 1)   # formal clasificado informal
            filas.append([col, gname, len(g), g.y.mean() * 100, g.p.mean() * 100,
                          roc_auc_score(g.y, g.p), (g.y == g.pred).mean() * 100, fn * 100, fp * 100])
err = pd.DataFrame(filas, columns=["Grupo", "Categoria", "n", "% informal real", "% informal predicho",
                                   "ROC-AUC", "Acierto %", "Informal->formal %", "Formal->informal %"])
print("\n--- ERRORES POR GRUPO ---\n", err.round(2).to_string(index=False))
err.round(2).to_csv("resultados/09_errores_por_grupo.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 5.4))
e = err.copy(); e["etq"] = e.Grupo.str.replace("_", "") + ": " + e.Categoria.astype(str)
e = e.sort_values("ROC-AUC")
ax.barh(e.etq, e["ROC-AUC"], color=[ROJO if v < err["ROC-AUC"].quantile(.25) else AZUL for v in e["ROC-AUC"]])
ax.axvline(roc_auc_score(yte, p_best), color="black", ls="--", lw=1, label="AUC global")
ax.set_xlim(.5, 1); ax.set_xlabel("ROC-AUC en el grupo"); ax.legend()
ax.set_title("Figura 16. Desempeno del modelo por grupo (rojo = 25 % mas bajo)")
fig.tight_layout(rect=(0, 0.03, 1, 1)); _w = err.loc[err["ROC-AUC"].idxmin()]; _b = err.loc[err["ROC-AUC"].idxmax()]
explicar(fig, 16,
    que="Revisión de justicia del modelo: mide si funciona igual de bien para hombres y mujeres, urbano y rural, indígenas y no indígenas, distintas edades y departamentos.",
    leer="Cada barra es el ROC-AUC del modelo dentro de un grupo (más larga = acierta mejor). La línea negra es el AUC global. Las barras rojas son el 25 % de grupos donde peor funciona.",
    concl=f"Rinde peor en '{_w['Grupo'].replace('_', '')}: {_w['Categoria']}' (AUC {_w['ROC-AUC']:.2f}) y mejor en '{_b['Grupo'].replace('_', '')}: {_b['Categoria']}' (AUC {_b['ROC-AUC']:.2f}). La brecha entre ambos es de {_b['ROC-AUC'] - _w['ROC-AUC']:.2f} puntos de AUC; entre más grande, menos parejo es el modelo.")
plt.show()

# %% ------------------------------------------------------------
# PASO 13: MODELADO P3 - REGRESION DEL INGRESO LABORAL
# ---------------------------------------------------------------
# Aqui SI se puede usar categoria_ocupacional y aporte AFP (no definen el objetivo).
d3 = df[(df.ocupado == 1) & (df.edad >= 14) & df.log_ingreso_laboral.notna()].copy()
num3 = ["edad", "anios_estudio", "horas_semana", "mujer", "rural", "indigena", "migrante_5a"]
cat3 = ["depto", "sector", "categoria_ocupacional", "tamano_establecimiento", "nivel_educ_grupo"]
X3, y3 = d3[num3 + cat3], d3.log_ingreso_laboral.values
tr3, te3 = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X3, y3, groups=d3.hogar_id))
reg = {"Ridge (lineal)": (Ridge(), {"alpha": [0.1, 1, 10, 100]}, True),
       "Random Forest": (RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
                         {"max_depth": [8, 14], "min_samples_leaf": [5, 20]}, False)}
sal3, pred3 = [], {}
for nom, (m, grid, esc) in reg.items():
    gs = GridSearchCV(Pipeline([("pre", armar_pre(num3, cat3, esc)), ("mod", m)]),
                      {f"mod__{k}": v for k, v in grid.items()},
                      scoring={"mae": "neg_mean_absolute_error", "r2": "r2"}, refit="r2",
                      cv=GroupKFold(5), n_jobs=-1)
    gs.fit(X3.iloc[tr3], y3[tr3], groups=d3.hogar_id.values[tr3])
    b = gs.best_index_
    p3 = gs.predict(X3.iloc[te3]); pred3[nom] = (gs.best_estimator_, p3)
    sal3.append({"Modelo": nom, "Hiperparametros": {k.replace("mod__", ""): v for k, v in gs.best_params_.items()},
                 "CV R2": f"{gs.cv_results_['mean_test_r2'][b]:.3f} ± {gs.cv_results_['std_test_r2'][b]:.3f}",
                 "CV MAE (log)": f"{-gs.cv_results_['mean_test_mae'][b]:.3f}",
                 "Test R2": r2_score(y3[te3], p3), "Test MAE (log)": mean_absolute_error(y3[te3], p3),
                 "Test RMSE (log)": np.sqrt(mean_squared_error(y3[te3], p3)),
                 "Error tipico (factor)": np.exp(mean_absolute_error(y3[te3], p3))})
sal3.append({"Modelo": "Linea base (media)", "Test R2": 0.0,
             "Test MAE (log)": mean_absolute_error(y3[te3], np.full(len(te3), y3[tr3].mean())),
             "Test RMSE (log)": np.sqrt(mean_squared_error(y3[te3], np.full(len(te3), y3[tr3].mean())))})
tab3 = pd.DataFrame(sal3)
print("\n=== P3: REGRESION DEL INGRESO (log) ===\n", tab3.round(3).T.to_string())
tab3.to_csv("resultados/10_modelos_ingreso.csv", index=False)
mej3 = max(pred3, key=lambda k: r2_score(y3[te3], pred3[k][1]))
res = y3[te3] - pred3[mej3][1]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
ax[0].scatter(pred3[mej3][1], y3[te3], s=5, alpha=.25, color=AZUL)
lim = [y3.min(), y3.max()]; ax[0].plot(lim, lim, color=ROJO, ls="--")
ax[0].set_xlabel("log(ingreso) predicho"); ax[0].set_ylabel("log(ingreso) real"); ax[0].set_title(f"Real vs. predicho ({mej3})")
ax[1].hist(res, bins=50, color=VERDE, edgecolor="white"); ax[1].axvline(0, color=ROJO, ls="--")
ax[1].set_xlabel("Residuo (log)"); ax[1].set_title("Distribucion de residuos")
ax[2].scatter(pred3[mej3][1], res, s=5, alpha=.25, color=MORADO); ax[2].axhline(0, color=ROJO, ls="--")
ax[2].set_xlabel("log(ingreso) predicho"); ax[2].set_ylabel("Residuo"); ax[2].set_title("Residuos vs. predicho")
fig.suptitle("Figura 17. Diagnostico del modelo de ingreso", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); _t = tab3.set_index("Modelo").loc[mej3]
explicar(fig, 17,
    que="Tres gráficos de diagnóstico del modelo que predice el ingreso laboral (en logaritmo): real vs. predicho, distribución de los errores y errores contra la predicción.",
    leer="Izquierda: cada punto es una persona; si el modelo fuera perfecto todos estarían sobre la línea roja. Centro: el residuo es el error (real − predicho); lo ideal es una campana centrada en 0. Derecha: lo ideal es una nube pareja sin forma, sin patrones.",
    concl=f"{mej3} explica {_t['Test R2'] * 100:.0f} % de la variación del log del ingreso (R² = {_t['Test R2']:.2f}) y se equivoca en promedio por un factor de ×{_t['Error tipico (factor)']:.2f}. Sirve para entender patrones, no para fijar sueldos.")
plt.show()

# Brecha ajustada (regresion lineal con controles): exp(coef) - 1 = efecto porcentual
lin = Pipeline([("pre", armar_pre(num3, cat3, escalar=False)), ("mod", LinearRegression())]).fit(X3, y3)
nm = [n.split("__")[1] for n in lin.named_steps["pre"].get_feature_names_out()]
coef = pd.Series(lin.named_steps["mod"].coef_, index=nm)
brecha = (np.exp(coef[["mujer", "rural", "indigena", "migrante_5a", "anios_estudio"]]) - 1) * 100
print("\nEfecto ajustado sobre el ingreso laboral (% , controlando las demas variables):\n", brecha.round(1))
brecha.round(2).to_csv("resultados/11_brechas_ingreso.csv")

# %% ------------------------------------------------------------
# PASO 14: DESEMPLEO Y MIGRACION COMO PROBLEMAS PREDICTIVOS (P4 y P5)
# ---------------------------------------------------------------
# P4: dentro de la PEA, quien esta desocupado?  P5: quien es migrante interno reciente?
d4 = df[(df.pea == 1)].copy(); d4["desocupado"] = d4.desocupado.astype(int)
NUM_4 = ["edad", "anios_estudio", "mujer", "rural", "indigena", "migrante_5a"]
R4 = entrenar_clasificacion(d4, "desocupado", NUM_4, ["depto", "nivel_educ_grupo"],
                            titulo="P4: desempleo dentro de la PEA")
d5 = df[df.migrante_interno_5a.notna()].copy(); d5["migrante_interno_5a"] = d5.migrante_interno_5a.astype(int)
NUM_5 = ["edad", "anios_estudio", "mujer", "rural", "indigena"]
R5 = entrenar_clasificacion(d5, "migrante_interno_5a", NUM_5, ["depto", "nivel_educ_grupo"],
                            titulo="P5: migrante interno reciente")
R4["tabla"].to_csv("resultados/12_modelos_desempleo.csv", index=False)
R5["tabla"].to_csv("resultados/13_modelos_migracion.csv", index=False)


def tabla_lift(R, n=10):
    """Deciles de riesgo: que % de los casos reales cae en el 10 %, 20 %... de mayor riesgo."""
    p = R["probs"][R["mejor"]]; y = R["yte"]
    o = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False).reset_index(drop=True)
    o["decil"] = pd.qcut(o.index, n, labels=range(1, n + 1))
    t = o.groupby("decil", observed=True).agg(personas=("y", "size"), casos=("y", "sum"), tasa=("y", "mean"))
    t["pct_casos_acum"] = t.casos.cumsum() / t.casos.sum() * 100
    t["lift"] = t.tasa / o.y.mean()
    return t


lift4, lift5 = tabla_lift(R4), tabla_lift(R5)
print("\nLIFT desempleo:\n", lift4.round(2).to_string(), "\n\nLIFT migracion:\n", lift5.round(2).to_string())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for a, L, t, c in [(ax[0], lift4, "Desempleo (P4)", NARANJA), (ax[1], lift5, "Migracion interna reciente (P5)", MORADO)]:
    a.bar(L.index.astype(int), L.lift, color=c); a.axhline(1, color="black", ls="--", lw=1)
    a.set_xlabel("Decil de riesgo (1 = mayor riesgo predicho)"); a.set_ylabel("Lift (veces la tasa promedio)")
    a.set_title(t)
    for i, (x_, v) in enumerate(zip(L.index.astype(int), L.lift)):
        a.text(x_, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
fig.suptitle("Figura 18. Focalizacion: cuanto mas casos concentra el modelo en los primeros deciles",
             fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); explicar(fig, 18,
    que="Gráfico de focalización (lift): muestra cuánto ayuda el modelo a ubicar dónde están los casos de desempleo y de migración interna reciente.",
    leer="Se ordena a las personas de mayor a menor riesgo predicho y se dividen en 10 grupos (deciles). Cada barra dice cuántas veces la tasa de ese grupo supera al promedio (lift). La línea punteada en 1 es el azar. Barras altas a la izquierda = el modelo concentra bien los casos.",
    concl=f"Desempleo: el 10 % de mayor riesgo tiene {lift4.lift.iloc[0]:.1f} veces la tasa media y reúne {lift4.pct_casos_acum.iloc[0]:.0f} % de los desocupados; el 40 % reúne {lift4.pct_casos_acum.iloc[3]:.0f} %. Migración: el 10 % reúne {lift5.pct_casos_acum.iloc[0]:.0f} % de los migrantes recientes y el 40 % reúne {lift5.pct_casos_acum.iloc[3]:.0f} %.")
plt.show()

# %% ------------------------------------------------------------
# PASO 15: INDICE DE VULNERABILIDAD LABORAL TERRITORIAL (IVLT) - idea propia
# ---------------------------------------------------------------
# Combina 5 dimensiones en un puntaje 0-100 (100 = mayor vulnerabilidad).
# Cada dimension se convierte en percentil entre las UPM y se promedia con pesos iguales.
dim = pd.DataFrame({
    "desempleo": upm_p.tasa_desempleo.rank(pct=True),
    "informalidad": upm_p.tasa_informalidad.rank(pct=True),
    "pobreza": upm_p.pct_pobre.rank(pct=True),
    "bajo_ingreso": 1 - upm_p.log_ing.rank(pct=True),
    "baja_educacion": 1 - upm_p.anios_estudio_media_pet.rank(pct=True)})
upm_p["IVLT"] = dim.mean(axis=1) * 100
rank_da = (upm_p.groupby(["depto", "area"]).IVLT.mean().sort_values(ascending=False)).reset_index()
rank_da["etq"] = rank_da.depto + " - " + rank_da.area
print("\n--- IVLT por departamento y area (promedio de UPM) ---\n", rank_da[["etq", "IVLT"]].round(1).to_string(index=False))
print("\nIVLT medio por cluster:\n", upm_p.groupby("cluster").IVLT.mean().round(1))
rank_da.round(2).to_csv("resultados/14_ivlt_depto_area.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.3, 1]})
rr = rank_da.sort_values("IVLT")
ax[0].barh(rr.etq, rr.IVLT, color=[ROJO if v > rr.IVLT.quantile(.75) else (VERDE if v < rr.IVLT.quantile(.25) else AZUL) for v in rr.IVLT])
for i, v in enumerate(rr.IVLT):
    ax[0].text(v + .4, i, f"{v:.0f}", va="center", fontsize=8)
ax[0].set_xlabel("IVLT (0-100)"); ax[0].set_title("Ranking por departamento y area")
ax[1].boxplot([upm_p[upm_p.cluster == c].IVLT for c in range(K_FINAL)], patch_artist=True,
              tick_labels=[f"C{c}" for c in range(K_FINAL)],
              boxprops=dict(facecolor="#CFE0F1", color=AZUL), medianprops=dict(color=ROJO))
ax[1].set_ylabel("IVLT de las UPM"); ax[1].set_title("IVLT por cluster")
fig.suptitle("Figura 19. Indice de Vulnerabilidad Laboral Territorial", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); explicar(fig, 19,
    que="Índice de Vulnerabilidad Laboral Territorial (IVLT): un puntaje de 0 a 100 que resume cinco problemas: desempleo, informalidad, pobreza, bajo ingreso y baja educación.",
    leer="100 = la situación más vulnerable. Izquierda: ranking de departamento y área (rojo = 25 % más vulnerable, verde = 25 % menos vulnerable). Derecha: cómo se reparte el IVLT en cada clúster de UPM.",
    concl=f"La zona más vulnerable es {rank_da.etq.iloc[0]} (IVLT {rank_da.IVLT.iloc[0]:.0f}) y la menos vulnerable es {rank_da.etq.iloc[-1]} (IVLT {rank_da.IVLT.iloc[-1]:.0f}).")
plt.show()

# %% ------------------------------------------------------------
# PASO 16: PREDICCIONES PARA LA TOMA DE DECISIONES (escenarios)
# ---------------------------------------------------------------
# Se parte de una persona "tipica" y se cambia una caracteristica a la vez.
# Es una HERRAMIENTA DE LECTURA DE RIESGO, no una sentencia sobre personas concretas.
cols2 = R_B["num"] + R_B["cat"]
base = {c: d2[c].median() for c in R_B["num"]}
base.update({c: d2[c].mode().iloc[0] for c in R_B["cat"]})
modelo_inf = R_B["modelos"][R_B["mejor"]]
ing_modelo = pred3[mej3][0]


def escenario(nombre, extra_ing=None, **cambios):
    f = {**base, **cambios}
    pi = corregir_prior(modelo_inf.predict_proba(pd.DataFrame([f])[cols2])[:, 1][0], R_B["prev"])
    f3 = {**{c: d3[c].median() for c in num3}, **{c: d3[c].mode().iloc[0] for c in cat3}}
    f3.update({k: v for k, v in cambios.items() if k in f3})
    f3.update(extra_ing or {})
    ing = np.exp(ing_modelo.predict(pd.DataFrame([f3])[num3 + cat3])[0])
    return {"Escenario": nombre, "Prob. de informalidad": pi * 100, "Ingreso esperado (Bs)": ing}


AGRO = dict(sector="Primario (agro)", grupo_ocupacional="Trabajadores en Agricultura, Pecuaria,Pesca y otros")
SERV = dict(sector="Terciario (servicios/comercio)", grupo_ocupacional="Trabajadores de Servicio y Vendedores")
esc = pd.DataFrame([
    escenario("Persona tipica (mediana / moda)"),
    escenario("Mujer rural, primaria, agro, cuenta propia (Potosi)", mujer=1, rural=1, depto="Potosí",
              nivel_educ_grupo="Primaria", anios_estudio=5, extra_ing=dict(tamano_establecimiento="1 persona"), **AGRO),
    escenario("Joven urbano de 20 anios, secundaria, servicios", edad=20, rural=0,
              nivel_educ_grupo="Secundaria", anios_estudio=12, **SERV),
    escenario("Profesional urbano (Santa Cruz), superior, asalariado",
              rural=0, depto="Santa Cruz", nivel_educ_grupo="Superior", anios_estudio=16,
              grupo_ocupacional="Profesionales científicos e intelectuales", sector=SERV["sector"],
              extra_ing=dict(categoria_ocupacional="Obrero(a)/Empleado(a)", tamano_establecimiento="50 o más")),
    escenario("Migrante reciente, urbano, secundaria, servicios", migrante_5a=1, migrante_nacimiento=1,
              rural=0, nivel_educ_grupo="Secundaria", anios_estudio=12, **SERV),
    escenario("Adulto mayor de 68 anios, urbano, servicios", edad=68, rural=0, **SERV)])
print("\n--- ESCENARIOS DE PREDICCION ---\n", esc.round(1).to_string(index=False))
esc.round(1).to_csv("resultados/15_escenarios.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.barh(esc.Escenario[::-1], esc["Prob. de informalidad"][::-1], color=AZUL)
for i, v in enumerate(esc["Prob. de informalidad"][::-1]):
    ax.text(v + .8, i, f"{v:.0f} %", va="center")
ax.set_xlim(0, 110); ax.set_xlabel("Probabilidad predicha de informalidad (%)")
ax.set_title("Figura 20. Probabilidad de informalidad por perfil (modelo P2-B)")
fig.tight_layout(rect=(0, 0.03, 1, 1)); _pc = "Prob. de informalidad"
explicar(fig, 20,
    que="Escenarios de predicción: la probabilidad de ser informal que calcula el modelo para seis perfiles de persona.",
    leer="Se parte de una persona típica (medianas y modas) y se cambian sus características. Cada barra es la probabilidad en %. Es una lectura de riesgo por perfil, no un veredicto sobre una persona real.",
    concl=f"La mayor probabilidad es para '{esc.loc[esc[_pc].idxmax(), 'Escenario']}' ({esc[_pc].max():.0f} %) y la menor para '{esc.loc[esc[_pc].idxmin(), 'Escenario']}' ({esc[_pc].min():.0f} %).")
plt.show()

# %% ------------------------------------------------------------
# PASO 17: MODELO DE PREDICCION FINAL (herramienta reutilizable)
# ---------------------------------------------------------------
# QUE HACE: (a) ajusta el UMBRAL de decision con predicciones "fuera de bolsa" (solo
# entrenamiento, sin mirar la prueba); (b) crea la funcion predecir_persona() que
# devuelve, para un perfil, la probabilidad de informalidad, el ingreso esperado y el
# nivel de riesgo de desempleo; (c) dibuja el mapa de probabilidades educacion x sector.
from sklearn.model_selection import cross_val_predict


def umbral_optimo(R, y_col_pos_es_minoritaria=True):
    """Busca el umbral que maximiza F1 (clase minoritaria) con predicciones de CV agrupada.
    Por que: el umbral 0,5 no es sagrado; en clases raras (desempleo 4,7 %) conviene moverlo."""
    mod = R["modelos"][R["mejor"]]
    p_oof = cross_val_predict(mod, R["Xtr"], R["ytr"], cv=GroupKFold(5), method="predict_proba",
                              groups=R["Xtr"].index.map(df.hogar_id).values)[:, 1]
    pos = 1 if R["prev"] <= 0.5 else 0
    yy = (R["ytr"] == pos).astype(int); pp_ = p_oof if pos == 1 else 1 - p_oof
    pr, rc, th = precision_recall_curve(yy, pp_)
    f1 = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)
    t_opt = th[np.argmax(f1)]
    # evaluar en PRUEBA con el umbral elegido en entrenamiento
    p_te = R["probs"][R["mejor"]]; yte_ = (R["yte"] == pos).astype(int)
    p_te = p_te if pos == 1 else 1 - p_te
    filas = []
    for nombre, u in [("Umbral 0,5 (por defecto)", 0.5), (f"Umbral optimo ({t_opt:.2f})", t_opt)]:
        pred_ = (p_te >= u).astype(int)
        filas.append([nombre, precision_score(yte_, pred_, zero_division=0),
                      recall_score(yte_, pred_), f1_score(yte_, pred_), pred_.mean() * 100])
    return pd.DataFrame(filas, columns=["Regla", "Precision", "Recall", "F1", "% marcado como positivo"]), (pr, rc, th, f1)


tab_u4, (pr4, rc4, th4, f14) = umbral_optimo(R4)
print("\n--- AJUSTE DE UMBRAL: DESEMPLEO (P4) ---\n", tab_u4.round(3).to_string(index=False))
tab_u4.round(3).to_csv("resultados/16_umbral_desempleo.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot(th4, pr4[:-1], color=AZUL, label="Precision"); ax.plot(th4, rc4[:-1], color=NARANJA, label="Recall")
ax.plot(th4, f14, color=VERDE, lw=2, label="F1"); ax.axvline(th4[np.argmax(f14)], color=GRIS, ls="--")
ax.set_xlabel("Umbral de decision"); ax.set_ylabel("Valor de la metrica"); ax.legend()
ax.set_title("Figura 21. Como cambia el equilibrio precision/recall al mover el umbral (P4)")
fig.tight_layout(rect=(0, 0.03, 1, 1)); _u = th4[np.argmax(f14)]
explicar(fig, 21,
    que="Curvas de precisión, recall y F1 según el umbral de decisión, para el modelo de desempleo. El umbral es la probabilidad desde la cual el modelo dice 'sí, esta persona está desocupada'.",
    leer="Precisión: de los que el modelo marca como desocupados, cuántos realmente lo son. Recall: de todos los desocupados reales, cuántos logra encontrar. Al subir el umbral la precisión sube y el recall baja. La línea punteada es el umbral que da el mejor equilibrio (F1 máximo).",
    concl=f"El mejor equilibrio se logra con umbral = {_u:.2f}. Con 0,5: precisión {tab_u4.Precision.iloc[0]:.2f} y recall {tab_u4.Recall.iloc[0]:.2f}; con el umbral óptimo: precisión {tab_u4.Precision.iloc[1]:.2f} y recall {tab_u4.Recall.iloc[1]:.2f}.")
plt.show()

# --- Datos base para predecir (medianas y modas, igual que en el Paso 16) ---
base4 = {c: d4[c].median() for c in NUM_4}
base4.update({c: d4[c].mode().iloc[0] for c in ["depto", "nivel_educ_grupo"]})
modelo_des = R4["modelos"][R4["mejor"]]
cortes_des = np.quantile(R4["probs"][R4["mejor"]], [0.6, 0.8, 0.9])   # deciles de riesgo (prueba)


def predecir_persona(**cambios):
    """Predice para UN perfil. Ejemplo:
       predecir_persona(edad=20, rural=0, depto="La Paz", nivel_educ_grupo="Secundaria", anios_estudio=12,
                        sector=SERV["sector"], grupo_ocupacional=SERV["grupo_ocupacional"])
    Devuelve: prob. de informalidad, ingreso esperado (Bs) y nivel de riesgo de desempleo.
    Es una LECTURA DE RIESGO POR PERFIL, no un veredicto sobre una persona."""
    f2 = {**base, **cambios}
    p_inf = corregir_prior(modelo_inf.predict_proba(pd.DataFrame([f2])[cols2])[:, 1][0], R_B["prev"])
    f3 = {**{c: d3[c].median() for c in num3}, **{c: d3[c].mode().iloc[0] for c in cat3}}
    f3.update({k: v for k, v in cambios.items() if k in f3})
    ing = float(np.exp(ing_modelo.predict(pd.DataFrame([f3])[num3 + cat3])[0]))
    f4 = {**base4, **{k: v for k, v in cambios.items() if k in base4}}
    p4 = modelo_des.predict_proba(pd.DataFrame([f4])[NUM_4 + ["depto", "nivel_educ_grupo"]])[:, 1][0]
    nivel = ("ALTO (10 % de mayor riesgo)" if p4 >= cortes_des[2] else
             "MEDIO-ALTO (20 % de mayor riesgo)" if p4 >= cortes_des[1] else
             "MEDIO (40 % de mayor riesgo)" if p4 >= cortes_des[0] else "BAJO")
    return pd.Series({"Prob. informalidad %": round(p_inf * 100, 1),
                      "Ingreso esperado Bs": round(ing, 0), "Riesgo de desempleo": nivel})


print("\n--- EJEMPLO DE PREDICCION ---")
print(predecir_persona(edad=20, rural=0, nivel_educ_grupo="Secundaria", anios_estudio=12, **SERV).to_string())

# --- Mapa de probabilidades: educacion x sector (area urbana) ---
sectores = d2.sector.value_counts().index[:4]
grupo_de = d2.groupby("sector").grupo_ocupacional.agg(lambda s: s.mode().iloc[0])
anios_de = {"Ninguno": 0, "Primaria": 5, "Secundaria": 12, "Superior": 16}
mapa = pd.DataFrame({s: [predecir_persona(rural=0, sector=s, grupo_ocupacional=grupo_de[s],
                                          nivel_educ_grupo=e, anios_estudio=anios_de[e])["Prob. informalidad %"]
                         for e in orden_edu] for s in sectores}, index=orden_edu)
print("\nProbabilidad de informalidad (%) por educacion y sector (urbano):\n", mapa.round(0).to_string())
mapa.to_csv("resultados/17_mapa_prob_informalidad.csv")
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.imshow(mapa.values, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(sectores))); ax.set_xticklabels([str(s)[:26] for s in sectores], fontsize=8)
ax.set_yticks(range(len(orden_edu))); ax.set_yticklabels(orden_edu); ax.grid(False)
for i in range(mapa.shape[0]):
    for j in range(mapa.shape[1]):
        ax.text(j, i, f"{mapa.values[i, j]:.0f}%", ha="center", va="center", fontsize=9)
plt.colorbar(im, label="Prob. de informalidad (%)")
ax.set_title("Figura 22. Probabilidad predicha de informalidad: educacion x sector")
fig.tight_layout(rect=(0, 0.03, 1, 1)); _s = mapa.stack(); _mx = _s.idxmax(); _mn = _s.idxmin()
explicar(fig, 22,
    que="Mapa de calor con la probabilidad predicha de informalidad al combinar el nivel educativo (filas) con el sector económico (columnas), para personas del área urbana.",
    leer="Cada casilla es una probabilidad en %. Color más rojo = más probabilidad de ser informal. Muestra de un vistazo cómo cambia el riesgo al combinar educación y sector.",
    concl=f"La probabilidad más alta es para educación '{_mx[0]}' en el sector '{_mx[1]}' ({_s.max():.0f} %) y la más baja para '{_mn[0]}' en '{_mn[1]}' ({_s.min():.0f} %).")
plt.show()

# %% ------------------------------------------------------------
# PASO 18: GUARDAR MODELO Y TABLAS PARA EL DASHBOARD
# ---------------------------------------------------------------
# QUE HACE: guarda el modelo entrenado (para usarlo sin reentrenar) y los CSV que se
# cargan en Power BI / Looker Studio. Solo se exportan AGREGADOS (sin folio de hogar).
from joblib import dump
dump(modelo_inf, "resultados/modelo_informalidad.joblib")
dump(modelo_des, "resultados/modelo_desempleo.joblib")
upm_p[["upm", "depto", "area", "cluster", "IVLT"] + VARS].round(4).to_csv(
    "resultados/18_dashboard_upm_clusters.csv", index=False)
geo_d.round(4).to_csv("resultados/19_dashboard_departamentos.csv", index=False)
print("\nListo. Archivos en 'resultados/':", len(os.listdir("resultados")))

# %% ------------------------------------------------------------
# PASO 19: COMO APLICAR EL MODELO EN UN SISTEMA (de la figura al uso real)
# ---------------------------------------------------------------
# Los graficos (Figuras 13-22) solo DEMUESTRAN que el modelo funciona. Para USARLO en un
# sistema hay 4 piezas:  (1) ENTRENAR una vez y GUARDAR el modelo,  (2) un modulo
# predictor que lo CARGA sin reentrenar,  (3) una INTERFAZ (formulario web o dashboard)
# que le pasa los datos de una persona/zona,  (4) la SALIDA para decidir (semaforo).
#
#   datos EH2025 --> entrenar (Pasos 1-17) --> paquete_modelo.joblib
#                                                    |
#   usuario llena formulario --> predictor.py --> probabilidad + semaforo --> decision humana
#
# 19.1 Guardar UN solo paquete con modelos + columnas + valores base + opciones validas
f3_base = {**{c: d3[c].median() for c in num3}, **{c: d3[c].mode().iloc[0] for c in cat3}}
paquete = {
    "version": "1.0", "fuente": "INE EH2025", "seed": SEED,
    "modelo_informalidad": modelo_inf, "cols_informalidad": cols2,
    "base_informalidad": base, "prev_informalidad": R_B["prev"],
    "modelo_desempleo": modelo_des, "cols_desempleo": NUM_4 + ["depto", "nivel_educ_grupo"],
    "base_desempleo": base4, "cortes_desempleo": cortes_des,
    "modelo_ingreso": ing_modelo, "cols_ingreso": num3 + cat3, "base_ingreso": f3_base,
    "opciones": {"depto": sorted(df.depto.unique()), "nivel_educ_grupo": orden_edu,
                 "sector": sorted(d2.sector.unique()),
                 "grupo_ocupacional": sorted(d2.grupo_ocupacional.unique())}}
dump(paquete, "resultados/paquete_modelo.joblib")

# 19.2 Modulo predictor.py: es lo que el sistema importa (no necesita datos ni reentrenar)
PREDICTOR = '''"""predictor.py - usa el paquete entrenado. Requiere: pandas, numpy, scikit-learn, joblib."""
import os
import numpy as np
import pandas as pd
from joblib import load

P = load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "paquete_modelo.joblib"))
OPCIONES = P["opciones"]


def _corregir_prior(p, prev):
    o = p / (1 - p + 1e-12) * prev / (1 - prev)
    return o / (1 + o)


def predecir(**cambios):
    """Recibe un perfil (los campos que falten se llenan con la persona tipica)."""
    f2 = {**P["base_informalidad"], **cambios}
    p_inf = _corregir_prior(P["modelo_informalidad"].predict_proba(
        pd.DataFrame([f2])[P["cols_informalidad"]])[:, 1][0], P["prev_informalidad"])
    f3 = {**P["base_ingreso"], **{k: v for k, v in cambios.items() if k in P["base_ingreso"]}}
    ing = float(np.exp(P["modelo_ingreso"].predict(pd.DataFrame([f3])[P["cols_ingreso"]])[0]))
    f4 = {**P["base_desempleo"], **{k: v for k, v in cambios.items() if k in P["base_desempleo"]}}
    p4 = P["modelo_desempleo"].predict_proba(pd.DataFrame([f4])[P["cols_desempleo"]])[:, 1][0]
    c = P["cortes_desempleo"]
    nivel = ("ALTO" if p4 >= c[2] else "MEDIO-ALTO" if p4 >= c[1] else "MEDIO" if p4 >= c[0] else "BAJO")
    return {"Prob. informalidad %": round(float(p_inf) * 100, 1), "Ingreso esperado Bs": round(ing, 0),
            "Riesgo de desempleo": nivel}


def predecir_lote(tabla):
    """Puntua una tabla completa (por ejemplo un CSV): agrega la prob. de informalidad."""
    t = tabla.copy()
    for c, v in P["base_informalidad"].items():
        if c not in t:
            t[c] = v
    p = P["modelo_informalidad"].predict_proba(t[P["cols_informalidad"]])[:, 1]
    t["prob_informalidad_pct"] = (_corregir_prior(p, P["prev_informalidad"]) * 100).round(1)
    return t
'''
open("resultados/predictor.py", "w", encoding="utf-8").write(PREDICTOR)

# 19.3 Interfaz web minima (Streamlit). Se ejecuta aparte:  pip install streamlit
#      y luego en la terminal:  streamlit run resultados/app_streamlit.py
APP = '''import streamlit as st
from predictor import predecir, OPCIONES

st.set_page_config(page_title="Lectura de riesgo laboral - EH2025", layout="centered")
st.title("Lectura de riesgo laboral por perfil")
st.caption("Modelo entrenado con la Encuesta de Hogares 2025 (INE). Es una herramienta de apoyo: "
           "NO decide sobre personas concretas.")
c1, c2 = st.columns(2)
edad = c1.slider("Edad", 14, 90, 30)
rural = 1 if c2.radio("Area", ["Urbana", "Rural"], horizontal=True) == "Rural" else 0
mujer = 1 if c1.radio("Sexo", ["Hombre", "Mujer"], horizontal=True) == "Mujer" else 0
depto = c2.selectbox("Departamento", OPCIONES["depto"])
nivel = c1.selectbox("Nivel educativo", OPCIONES["nivel_educ_grupo"], index=2)
anios = c2.slider("Anios de estudio", 0, 20, 12)
sector = c1.selectbox("Sector", OPCIONES["sector"])
ocup = c2.selectbox("Grupo ocupacional", OPCIONES["grupo_ocupacional"])
horas = st.slider("Horas de trabajo por semana", 1, 84, 40)
mig = 1 if st.checkbox("Migrante reciente (ultimos 5 anios)") else 0
if st.button("Calcular"):
    r = predecir(edad=edad, rural=rural, mujer=mujer, depto=depto, nivel_educ_grupo=nivel,
                 anios_estudio=anios, sector=sector, grupo_ocupacional=ocup, horas_semana=horas,
                 migrante_5a=mig)
    a, b, c = st.columns(3)
    a.metric("Prob. de informalidad", f"{r['Prob. informalidad %']} %")
    b.metric("Ingreso esperado", f"{r['Ingreso esperado Bs']:,.0f} Bs")
    c.metric("Riesgo de desempleo", r["Riesgo de desempleo"])
    st.info("Lectura de riesgo por perfil, basada en promedios de la encuesta. "
            "Debe complementarse con criterio humano.")
'''
open("resultados/app_streamlit.py", "w", encoding="utf-8").write(APP)

# 19.4 PRUEBA: el predictor cargado desde disco debe dar EXACTAMENTE lo mismo que en memoria
import importlib.util
_sp = importlib.util.spec_from_file_location("predictor", "resultados/predictor.py")
predictor = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(predictor)
_perfil = dict(edad=20, rural=0, nivel_educ_grupo="Secundaria", anios_estudio=12, **SERV)
_a, _b = predecir_persona(**_perfil), predictor.predecir(**_perfil)
print("\n--- PRUEBA DEL SISTEMA (predictor.py cargado desde disco) ---")
print("En memoria:", dict(_a))
print("Desde disco:", _b)
assert _a["Prob. informalidad %"] == _b["Prob. informalidad %"], "El predictor no coincide"
print("OK: coinciden. Uso por lote:\n",
      predictor.predecir_lote(d2[NUM_P + NUM_T + CAT_P + CAT_T].head(5))[["edad", "depto", "prob_informalidad_pct"]].to_string())

# 19.5 Guion de exposicion con la explicacion de TODAS las figuras (para leer al exponer)
with open("resultados/guion_exposicion.txt", "w", encoding="utf-8") as fh:
    for n, tit, que, leer, concl in GUION:
        fh.write(f"{tit}\n  QUE ES: {que}\n  COMO LEERLA: {leer}\n  QUE MUESTRA: {concl}\n\n")
print(f"\nGuion de exposicion: resultados/guion_exposicion.txt ({len(GUION)} figuras) | "
      "Figuras PNG: resultados/figuras/")