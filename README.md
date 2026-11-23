# Cáncer de pulmón (C34) — Supervivencia y modelos predictivos

Análisis del Registro Hospitalario de Cáncer (RHC) de São Paulo. El notebook
`CancerPulmon.ipynb` filtra los pacientes con topografía `C34` (bronquios y
pulmón) y hace limpieza, análisis exploratorio, modelos de clasificación
(Regresión Logística, Random Forest, XGBoost) y supervivencia (Kaplan-Meier y
Cox).

## Requisitos

- Linux con [micromamba](https://mamba.readthedocs.io/) instalado.
- El archivo `RHC_SP_2000_2026_GERAL.DBF` (2.87 GB). No está en el repo.
- RAM libre suficiente para el notebook. El pico de memoria aún no está medido; en la máquina de desarrollo hay 7.5 GiB totales.

El entorno está en `environment.yml` (Python 3.12, conda-forge). Las
especificaciones de la máquina de desarrollo están en
`especificaciones_mi_maquina_fran.txt`.

## Puesta en marcha

```bash
# 1. Crear el entorno (una sola vez)
micromamba create -n cancer_pulmon -f environment.yml -y

# 2. Registrar el kernel con el nombre que usa el notebook (una sola vez)
micromamba run -n cancer_pulmon python -m ipykernel install --user \
  --name cancer_pulmon --display-name "Cancer Pulmon - Python"

# 3. Poner el DBF en ./data/ con un enlace simbólico (no copia los 2.87 GB)
mkdir -p data
ln -s /ruta/al/RHC_SP_2000_2026_GERAL.DBF data/RHC_SP_2000_2026_GERAL.DBF

# 4. Abrir Jupyter desde la carpeta del repo
micromamba run -n cancer_pulmon jupyter lab
```

En JupyterLab, abre `CancerPulmon.ipynb`, elige el kernel **Cancer Pulmon -
Python** y ejecuta **Run All**. Los gráficos y tablas se muestran dentro del
notebook.

La celda 3 busca el DBF en `./`, `./data/` y `./RHC_SP_2000_2026_GERAL/`. Si
no lo encuentra, intenta descomprimir un `.zip`. El zip del repo es un puntero
de Git LFS de 134 bytes y no contiene datos, así que el enlace del paso 3 es
necesario.

## Salidas

Las crea el notebook; `data/` y `outputs/` están en `.gitignore`.

| Carpeta | Archivo | Contenido |
|---|---|---|
| `data/` | `cancer_pulmon_dbf_c34.parquet` | Caché de los pacientes C34 leídos del DBF |
| `data/` | `pulmon_cohorte_completa_tesis.parquet` / `.csv` | Cohorte completa con variables derivadas |
| `data/` | `c34_cohorte_cardoso_binaria.csv` | Cohorte filtrada según el criterio de Cardoso et al. |
| `data/` | `c34_metricas_modelos_ml.csv` | Métricas de los modelos de clasificación |
| `outputs/` | 6 archivos `fig_*.png` | Figuras de nulos, boxplots, cruces, ML, importancia y Cox |

La primera ejecución lee el DBF completo (1,398,773 registros) y crea la
caché. Las siguientes lo usan si existe `cancer_pulmon_dbf_c34.parquet`. Para
forzar la relectura, cambia `FORZAR_EXTRACCION_DBF = True` en la celda 3.

## Problemas conocidos

- **Celda 1, instalación repetida:** la comprobación usa
  `__import__(pkg.replace("-", "_"))`. Para `scikit-learn` busca el módulo
  `scikit_learn`, que no existe, así que se ejecuta `pip install scikit-learn`
  en cada corrida. No cambia la versión instalada, pero es innecesario.
- **Guardar sobrescribe las salidas:** las 18 celdas con código tienen salidas
  de una ejecución anterior. Si guardas el notebook después de ejecutarlo, el
  `git diff` se llena de cambios en las celdas.
- **RAM:** la máquina de desarrollo tiene 7.5 GiB. No se ha medido el pico de
  memoria del notebook.

## Reglamento de entrega (pendiente)

El profesor pidió un `.zip` con `1_setup_data.py`, `2_train.py`,
`requirements.txt` y este README, sin la carpeta de datos. Los dos scripts
aún no existen; el notebook es el pipeline actual.
