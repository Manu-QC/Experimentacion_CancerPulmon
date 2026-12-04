# Cáncer de pulmón (C34): limpieza, exploración y supervivencia

**Objetivo:** construir y evaluar modelos para el tiempo hasta el óbito por cáncer en la cohorte C34 del Registro Hospitalario de Cáncer de São Paulo (RHC-SP). El pipeline principal está en `notebooks/04_modelado_supervivencia.ipynb` y sus utilidades en `src/cp_survival.py`.

**Estado:** limpieza y exploración documentadas; el notebook de modelado de supervivencia ya está incorporado, pero aún no tiene celdas ejecutadas ni resultados guardados. `03_extra_modelado.ipynb` queda como análisis alternativo heredado, no como pipeline principal.

## Estructura

```
notebooks/
  01_limpieza.ipynb            Limpieza y trazabilidad (texto, duplicados, valores imposibles, nulos)
  02_exploracion.ipynb         Relaciones, variables añadidas, opciones de objetivo, incidencia acumulada
  03_extra_modelado.ipynb      Análisis alternativo anterior; no es el pipeline principal
  04_modelado_supervivencia.ipynb Pipeline principal: supervivencia, riesgos competitivos y evaluación
src/
  cp_survival.py               Preparación, codificación, modelos, métricas y censura IPCW
  construir_nb04.py            Genera el notebook 04
  ejecutar_nb.py               Ejecuta un notebook guardando sus resultados
cuadernos_referencia/          Notebooks anteriores. Sin cambios de contenido
environment.yml                Entorno micromamba (Python 3.12; dependencias de notebooks/modelos)
especificaciones_mi_maquina_fran.txt
data/                          Datos y resultados tabulares locales; no versionados
outputs/                       Figuras generadas; no versionadas
RHC_SP_2000_2026_GERAL.zip     DBF comprimido, almacenado con Git LFS
```

## Puesta en marcha

```bash
# 1. Crear el entorno (una sola vez)
micromamba create -n cancer_pulmon -f environment.yml -y

# 2. Registrar el kernel con el nombre que usan los notebooks (una sola vez)
micromamba run -n cancer_pulmon python -m ipykernel install --user \
  --name cancer_pulmon --display-name "Cancer Pulmon - Python"

# 3. Obtener el archivo grande con Git LFS y preparar la entrada del DBF
git lfs pull
mkdir -p data
unzip -j RHC_SP_2000_2026_GERAL.zip 'RHC_SP_2000_2026_GERAL.DBF' -d data

# 4. Abrir Jupyter desde la raíz del repo
micromamba run -n cancer_pulmon jupyter lab
```

Si ya tienes el DBF en otro lugar, puedes enlazarlo en `data/` en vez de extraerlo. Ejecuta los notebooks en este orden, con el kernel **Cancer Pulmon - Python** y **Run All**:

1. `01_limpieza.ipynb`. Genera `data/cohorte_c34_limpia.parquet` y los archivos de trazabilidad. Si existe `data/cancer_pulmon_dbf_c34.parquet`, lo usa como caché y evita releer el DBF.
2. `02_exploracion.ipynb`. Lee la cohorte limpia y produce la exploración descriptiva.
3. `04_modelado_supervivencia.ipynb`. Pipeline principal; requiere la cohorte limpia y genera tablas CSV en `data/` y figuras en `outputs/`.
4. `03_extra_modelado.ipynb`. Opcional y heredado; sus resultados no sustituyen los de 04.

También puedes ejecutar el notebook 04 desde la raíz y guardar las salidas en el propio archivo:

```bash
micromamba run -n cancer_pulmon python src/ejecutar_nb.py notebooks/04_modelado_supervivencia.ipynb
```

Para reconstruir el notebook 04 desde el generador: `micromamba run -n cancer_pulmon python src/construir_nb04.py`.

## Modelado de supervivencia

El objetivo principal es el tiempo desde la primera consulta (`DTCONSULT`) hasta el óbito por cáncer (`ULTINFO = 3`). El óbito por otra causa (`ULTINFO = 4`) se trata como evento competidor; los pacientes vivos (`ULTINFO = 1/2`) quedan censurados. El origen desde diagnóstico (`DTDIAG`) se contempla como análisis de sensibilidad.

- Partición estratificada 60/20/20 para entrenamiento, validación y prueba. Las medianas, categorías, hazard basal y distribución de censura se ajustan usando entrenamiento.
- Conjuntos de predictores R0, R1 y R2, con ablación de Cox ridge y XGBoost-AFT. La optimización de hiperparámetros usa Optuna en validación.
- Comparación de Cox basal, Cox ridge, XGBoost-Cox, XGBoost-AFT y ensemble. Incluye C-index, bootstrap pareado, AUC(t), Brier con IPCW, calibración con Aalen-Johansen, validación cruzada de cinco pliegues, validación temporal y SHAP.
- Tratamientos posteriores a la consulta se excluyen del modelo principal por posible sesgo de tiempo inmortal; se incluyen solo en un análisis de sensibilidad.
- Archivos que genera el notebook: `data/c34_ablacion_supervivencia.csv`, `data/c34_comparacion_modelos_supervivencia.csv`, `data/c34_calibracion_tdauc.csv`, `data/c34_importancia_shap.csv` y figuras en `outputs/`.

El notebook está incorporado, pero sus celdas todavía no se han ejecutado en la versión del repositorio descrita aquí; por tanto, no hay métricas finales documentadas.

## Población de análisis

- **Fuente:** RHC de São Paulo, registro de pacientes atendidos en hospitales registrados, con diagnóstico entre 2000 y 2026. No es el censo de todos los casos de cáncer de pulmón del estado.
- **Inclusión:** `TOPOGRUP` empieza por C34 (CIE-10, tumor maligno de bronquios y pulmón). Las topografías presentes son C340 a C349.
- **Exclusión en la limpieza:** 91 duplicados por clave clínica y 34 valores imposibles.
- **Resultado:** 64,790 pacientes (de 64,915 registros C34).
- **Histologías hematológicas:** 459 pacientes de la cohorte limpia tienen morfología que empieza por 9 (`flag_morfologia_9`; 461 en la caché bruta). Se conservan, según la decisión del proyecto. Su presencia en vivos es mayor que en óbitos por cáncer (ver Variables añadidas).

## Limpieza: decisiones

Todas quedan registradas en `data/trazabilidad_limpieza.csv`.

- **Texto:** espacios repetidos fuera, mayúsculas y sin tildes. Cadena vacía → nulo. Así `São Paulo` y `SAO PAULO` quedan iguales. Antes de este cambio, 1,186,119 cadenas vacías no contaban como nulos.
- **Duplicados:** 0 exactos y 91 por clave clínica (fecha de diagnóstico, edad, sexo, municipio, topografía y morfología). Se conserva el de `DTULTINFO` más reciente. El DBF no tiene identificador de paciente, así que el segundo nivel de la guía usa esta clave.
- **Valores imposibles:** 34 filas eliminadas. Edad menor a 1 año (5), `DTULTINFO` anterior a `DTCONSULT` (8), `DTULTINFO` anterior a `DTDIAG` (1), `DTRECIDIVA` anterior a `DTDIAG` (20).
- **Columnas:** 28 con ≥ 90 % de nulos, eliminadas.
- **Nulos categóricos entre 0 y 5 %:** `DESCONOCIDO`.
- **Nulos numéricos:** no se imputan en la limpieza. Imputar con la mediana antes de partir los datos introduce fuga. La imputación irá dentro del pipeline de entrenamiento. `CLINICA` (4.04 %) queda pendiente.

## Definiciones verificadas

Fuente: diccionario de datos del RHC de São Paulo (FOSP, revisión 29/07/2024), [dicionario_de_dados-RHC-1.pdf](https://fosp.saude.sp.gov.br/wp-content/uploads/dicionario_de_dados-RHC-1.pdf).

- **ULTINFO** (última información sobre el paciente, p. 11): 1 = vivo, con cáncer · 2 = vivo, SOE · 3 = óbito por cáncer · 4 = óbito por otras causas, SOE.
- **TRATCONS** (p. 12): diferencia en días entre consulta y tratamiento. Se verifica como `DTTRAT − DTCONSULT`.
- **DIAGTRAT** (p. 12): diferencia en días entre tratamiento y diagnóstico. Se verifica como `DTTRAT − DTDIAG`.
- **CONSDIAG** (p. 12): diferencia en días entre consulta y diagnóstico. En los datos es el valor absoluto de `DTDIAG − DTCONSULT` (64,790 de 64,790 filas).
- **ECGRUP:** grupo de estadiamiento clínico. Sus códigos `X`, `Y` y `0` no están descritos en el texto que leí.
- **CIRURGIA:** tratamiento recibido en el hospital = cirugía (0 = no, 1 = sí).

SOE significa «sem outra especificação» (sin otra especificación).

## Variables añadidas

| Variable | Qué es | Asociación con ULTINFO | Uso |
|---|---|---|---|
| `dias_seguimiento` | DTULTINFO − DTDIAG, en días | η = 0.51 | No predictor: depende de la última información |
| `anio_dx` | Año del diagnóstico | η = 0.35 | Confusor: los diagnósticos recientes tienen censura |
| `dias_consulta_dx` | DTDIAG − DTCONSULT, con signo | η = 0.04 | Identidad con TRATCONS; el signo se pierde en CONSDIAG |
| `flag_sin_fecha_tratamiento` | Sin DTTRAT | V = 0.15 | Ausencia informativa; aparece en 24 % de óbitos por cáncer |
| `flag_consulta_posterior_dx` | Consulta posterior al diagnóstico | V = 0.05 | Afecta a 31 % de las filas; por revisar |
| `flag_morfologia_9` | Morfología que empieza por 9 | V = 0.085 | Más frecuente en vivos; se conserva |

`fila_c34` es un identificador artificial y no entra en el análisis.

**Censura por año:** en 2021–2026, 22.5 % de los pacientes sigue vivo con cáncer; en 2005 o antes, 0.6 %. La mediana de seguimiento está entre 232 y 266 días en todos los periodos. Un binario sin tiempo tomaría a los pacientes recientes como negativos.

## Opciones de objetivo (exploración, sin entrenamiento)

| Opción | Pacientes usados | Positivos | % positivos | Excluidos |
|---|---:|---:|---:|---:|
| T1 · óbito por cáncer frente a resto | 64,790 | 47,788 | 73.8 | 0 |
| T2 · óbito por cáncer frente a vivo (excluye otra causa) | 56,770 | 47,788 | 84.2 | 8,020 |
| T3 · óbito por cáncer en ≤ 1 año, con censura | 62,512 | 33,701 | 53.9 | 2,278 |
| T3 · óbito por cáncer en ≤ 3 años, con censura | 59,675 | 45,012 | 75.4 | 5,115 |
| T3 · óbito por cáncer en ≤ 5 años, con censura | 58,515 | 46,832 | 80.0 | 6,275 |
| T4 · tiempo hasta óbito por cáncer (cause-specific) | 64,790 | 47,788 eventos | — | censura |

**Incidencia acumulada** (Aalen-Johansen, con la otra causa como evento competidor): óbito por cáncer 53 % a 1 año, 73 % a 3 años y 77 % a 5 años. Óbito por otra causa: 6 %, 10 % y 11 %.

**Lectura exploratoria:** T1 y T2 no usan el tiempo, y T2 excluye la competencia de otra causa. T3 necesita censura. T4 usa todos los pacientes y produce una curva. El notebook 04 implementa T4 como objetivo principal; su evaluación y las métricas siguen pendientes de ejecución y revisión.

## Hallazgos de exploración

- **Identidad:** `TRATCONS` = `DIAGTRAT` + `dias_consulta_dx` en las 51,242 filas con datos, sin excepciones. El VIF de las tres variables es infinito. Propuesta: quitar `TRATCONS` de los predictores.
- **Fuga:** `dias_seguimiento` tiene η = 0.59 con el óbito por cáncer a 3 años. Es la asociación más alta y no debe usarse como predictor.
- **Pearson frente a Spearman:** `CONSDIAG`–`TRATCONS` da r = 0.66 y ρ = 0.32. Los valores extremos inflan Pearson.
- **Frente al objetivo a 3 años:** `ECGRUP` (V = 0.39) y `CIRURGIA` (V = 0.31) son las predictoras categóricas más fuertes. `IDADE` tiene η = 0.03, pero su efecto en Cox es significativo: una muestra grande detecta efectos pequeños.
- **Cirugía:** la incidencia de óbito por cáncer a 3 años es 80 % sin cirugía y 43 % con cirugía. Es un indicio, no un efecto causal: la cirugía depende del estadio.

## Pendientes

1. **Validar el modelado:** ejecutar 04 de punta a punta en el entorno y revisar las métricas, gráficos y supuestos; el notebook no tiene salidas guardadas todavía.
2. **Decisiones abiertas del análisis exploratorio:** confirmar el signo de `CONSDIAG`, el significado de `X`, `Y` y `0` en `ECGRUP`, y por qué 31 % de las consultas son posteriores al diagnóstico.
3. **Decisiones de limpieza abiertas:** `DTRECIDIVA` anterior al diagnóstico elimina el registro (como pide la guía; si se prefiere anular solo el campo, se cambia en 01, sección 7); `CLINICA` (código numérico de 40 niveles) requiere revisar su tratamiento.

## Problemas conocidos

- Guardar un notebook después de ejecutarlo cambia las salidas y ensucia el `git diff`.
- El borrador de la tesis todavía dice que los códigos de `ULTINFO` están pendientes, imputa con mediana antes de partir los datos (la guía lo prohíbe) y habla de 13 columnas eliminadas, mientras que el cálculo actual con texto normalizado da 28. Eso se corrige en el texto, fuera de este repositorio.

## Reglamento de entrega (pendiente)

El profesor pidió un `.zip` con `1_setup_data.py`, `2_train.py`, `requirements.txt` y este README, sin la carpeta de datos. Esos scripts aún no existen; el pipeline actual está implementado en notebooks y `src/`.
