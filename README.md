# Cáncer de pulmón (C34): limpieza, exploración y extra de modelado

**Objetivo del proyecto:** optimizar un modelo ensemble con ingeniería de características y SHAP para predecir la supervivencia en cáncer de pulmón. Se exploran también alternativas: clasificación binaria, deep learning y explicabilidad (XAI).

**Fase actual:** limpieza y exploración. El entrenamiento no ha comenzado. `03_extra_modelado` se mantiene como referencia.

## Estructura

```
notebooks/
  01_limpieza.ipynb            Limpieza y trazabilidad (texto, duplicados, valores imposibles, nulos)
  02_exploracion.ipynb         Relaciones, variables añadidas, opciones de objetivo, incidencia acumulada
  03_extra_modelado.ipynb      Extra, no prioritario. Usa todavía el objetivo anterior (ver Pendientes)
cuadernos_referencia/          Notebooks anteriores. Sin cambios de contenido
environment.yml                Entorno micromamba (Python 3.12)
especificaciones_mi_maquina_fran.txt
data/                          No versionado. Caché, cohorte limpia y tablas
outputs/                       No versionado. Figuras (outputs/anterior/ guarda figuras reemplazadas)
```

## Puesta en marcha

```bash
# 1. Crear el entorno (una sola vez)
micromamba create -n cancer_pulmon -f environment.yml -y

# 2. Registrar el kernel con el nombre que usan los notebooks (una sola vez)
micromamba run -n cancer_pulmon python -m ipykernel install --user \
  --name cancer_pulmon --display-name "Cancer Pulmon - Python"

# 3. Enlazar el DBF en data/ (no copia los 2.87 GB)
mkdir -p data
ln -s /ruta/al/RHC_SP_2000_2026_GERAL.DBF data/RHC_SP_2000_2026_GERAL.DBF

# 4. Abrir Jupyter desde la raíz del repo
micromamba run -n cancer_pulmon jupyter lab
```

Ejecuta los notebooks en este orden, con el kernel **Cancer Pulmon - Python** y **Run All**:

1. `01_limpieza.ipynb`. Genera la cohorte limpia.
2. `02_exploracion.ipynb`. Lee la cohorte limpia.
3. `03_extra_modelado.ipynb`. Opcional.

Si existe la caché `data/cancer_pulmon_dbf_c34.parquet`, 01 la usa y no lee el DBF.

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

**Lectura preliminar:** T1 y T2 no usan el tiempo, y T2 excluye la competencia de otra causa. T3 necesita censura. T4 usa todos los pacientes y produce una curva, que da más información que un sí o no. Propuesta: T4 como objetivo principal y T3 a 1 y 3 años como derivados binarios. **Pendiente de tu decisión.**

## Hallazgos de exploración

- **Identidad:** `TRATCONS` = `DIAGTRAT` + `dias_consulta_dx` en las 51,242 filas con datos, sin excepciones. El VIF de las tres variables es infinito. Propuesta: quitar `TRATCONS` de los predictores.
- **Fuga:** `dias_seguimiento` tiene η = 0.59 con el óbito por cáncer a 3 años. Es la asociación más alta y no debe usarse como predictor.
- **Pearson frente a Spearman:** `CONSDIAG`–`TRATCONS` da r = 0.66 y ρ = 0.32. Los valores extremos inflan Pearson.
- **Frente al objetivo a 3 años:** `ECGRUP` (V = 0.39) y `CIRURGIA` (V = 0.31) son las predictoras categóricas más fuertes. `IDADE` tiene η = 0.03, pero su efecto en Cox es significativo: una muestra grande detecta efectos pequeños.
- **Cirugía:** la incidencia de óbito por cáncer a 3 años es 80 % sin cirugía y 43 % con cirugía. Es un indicio, no un efecto causal: la cirugía depende del estadio.

## Pendientes

1. **Objetivo:** confirmar T4 como principal y T3 a 1 y 3 años como derivados, o elegir otra combinación.
2. **Notebook 03:** todavía usa `obito_geral` (óbito por cualquier causa, códigos 3 y 4) como evento. Debe cambiarse al objetivo que elijas. No se cambia todavía.
3. **Predictores:** quitar `dias_seguimiento` y `TRATCONS`. Decidir si `anio_dx` entra como ajuste temporal o se excluye.
4. **Partición y validación:** la guía pide Train / Validation / Test y no está implementada. Solo hay Train/Test 80/20. Las AUC cambian ~0.01 entre ejecuciones con 26 filas menos, así que hace falta validación cruzada.
5. **Selección de variables:** la tabla de decisiones de la guía (descartar |r| < 0.10; suprimir |r| > 0.80 o VIF ≥ 5) no está implementada.
6. **Revisión de atípicos:** se detectan con IQR, pero falta la revisión por dominio.
7. **Por confirmar con el diccionario:** si `DTULTINFO` es la fecha de la muerte en los fallecidos (el diccionario no lo dice); si el signo de `CONSDIAG` se conserva; qué significan `X`, `Y` y `0` en `ECGRUP`; por qué 31 % de las consultas son posteriores al diagnóstico.
8. **Decisiones de limpieza abiertas:** `DTRECIDIVA` anterior al diagnóstico elimina el registro (como pide la guía; si prefieres anular solo el campo, se cambia en 01, sección 7); `CLINICA` (código numérico de 40 niveles) sin tratar.

## Problemas conocidos

- Guardar un notebook después de ejecutarlo cambia las salidas y ensucia el `git diff`.
- El borrador de la tesis todavía dice que los códigos de `ULTINFO` están pendientes, imputa con mediana antes de partir los datos (la guía lo prohíbe) y habla de 13 columnas eliminadas, mientras que el cálculo actual con texto normalizado da 28. Eso se corrige en el texto, fuera de este repositorio.

## Reglamento de entrega (pendiente)

El profesor pidió un `.zip` con `1_setup_data.py`, `2_train.py`, `requirements.txt` y este README, sin la carpeta de datos. Los scripts aún no existen; el pipeline actual son los notebooks.
