# Guía Completa del Proyecto: Análisis de Cáncer de Pulmón (RHC São Paulo)

Este documento explica desde cero todo lo que hace tu proyecto, cómo está configurada tu computadora, cómo ejecutar tu notebook `CancerPulmon.ipynb` en Visual Studio Code con un solo clic en **Run All**, qué hace cada bloque de código paso a paso y cómo cumplir el reglamento de entrega del profesor.

---

## 1. ¿Cómo ejecutar el proyecto ahora mismo en VS Code?

Ya dejé todo configurado e instalado en tu computadora (tanto en un entorno virtual limpio llamado `venv` como en tu Python principal, además de corregir todas las rutas del notebook).

Solo tienes que seguir estos 3 pasos:

1. **Abrir el archivo:** Abre Visual Studio Code, abre la carpeta `Experimentacion` y haz clic sobre el archivo `CancerPulmon.ipynb`.
2. **Verificar el Kernel (Intérprete de Python):** Mira en la esquina superior derecha de la pestaña del notebook. Si dice **Python 3.12.10** o **venv (Python 3.12.10)**, ya está listo. Si dice **"Select Kernel"**, haz clic ahí, luego en **"Python Environments..."** y elige **`venv (Python 3.12.10)`**.
3. **Ejecutar todo:** Haz clic en el botón **"Run All"** (Ejecutar todo) que aparece en la barra superior del notebook.
   * *Nota sobre el tiempo:* La Celda 2 lee el archivo gigante de 2.67 GB (`RHC_SP_2000_2026_GERAL.DBF`) que ya tienes extraído en tu carpeta `RHC_SP_2000_2026_GERAL`. Esa celda tardará alrededor de **1 a 2 minutos** mientras filtra los 64,915 pacientes de cáncer de pulmón. Todas las demás celdas corren en pocos segundos.

---

## 2. ¿De qué trata este proyecto? (Explicación desde cero)

* **Fuente de datos:** El Registro Hospitalario de Cáncer (RHC) del estado de São Paulo, Brasil (`RHC_SP_2000_2026_GERAL.DBF`), que contiene millones de registros históricos de pacientes oncológicos desde el año 2000 hasta 2026 en un archivo de 2.67 GB.
* **Filtro específico:** Como el archivo completo tiene todos los tipos de cáncer, el código filtra únicamente a los pacientes cuyo código médico CIE-10 (`TOPOGRUP`) empieza con **`C34`**, que corresponde a **Cáncer de Bronquios y Pulmón**. Esto extrae exactamente **64,915 pacientes**.
* **Objetivo de Inteligencia Artificial:** Limpiar los datos clínicos y demográficos de esos 64,915 pacientes para predecir la variable **`ULTINFO`** (Última Información / Estado Vital del paciente: si sigue vivo con cáncer, vivo sin cáncer, falleció por cáncer o falleció por otra causa).

---

## 3. Explicación detallada del código (`CancerPulmon.ipynb` celda por celda)

El notebook originalmente venía de Google Colab y tenía rutas que solo existen en los servidores de Google (como `/content/dataset/`) y comandos exclusivos de Linux (`!unzip`, `!mkdir -p`). Todo eso ya fue corregido a **Python puro con rutas relativas locales** para que funcione en tu Windows y en el Ubuntu del profesor.

A continuación se explica qué hace cada una de las **9 celdas de código**:

### Celda 1: Preparación de carpetas y localización automática del archivo `.DBF`
* **Qué hacía antes en Colab:** Ejecutaba `!pip install dbfread`, creaba `/content/dataset/` y descomprimía un `.zip` con `!unzip`. Eso daba error en Windows.
* **Qué hace ahora en tu PC:**
  1. Crea automáticamente las carpetas locales `./data` y `./outputs` si no existen.
  2. Busca automáticamente tu archivo `RHC_SP_2000_2026_GERAL.DBF` ya extraído dentro de tu carpeta `./RHC_SP_2000_2026_GERAL` (o dentro de `./data`).
  3. Si en algún momento no estuviera extraído pero existiera el archivo `.zip`, lo descomprime automáticamente usando la librería nativa `zipfile` de Python.
  4. Muestra en pantalla la ruta encontrada y su tamaño (`2.67 GB`).

### Celda 2: Lectura inteligente (Streaming) y filtrado de Cáncer de Pulmón (`C34`)
* **Por qué es importante:** Si intentáramos cargar de golpe un archivo de 2.67 GB en `pandas`, la memoria RAM se saturaría.
* **Cómo lo resuelve el código:**
  1. Usa `DBF(ruta_dbf, encoding='latin1', load=False)`. El parámetro `load=False` hace que Python lea el archivo fila por fila desde el disco duro sin cargarlo todo en la memoria RAM.
  2. Revisa la columna `TOPOGRUP` de cada paciente. Si empieza con `'C34'` (Cáncer de Pulmón), guarda ese paciente en la lista `datos_pulmon`.
  3. Convierte únicamente esos **64,915 pacientes** en una tabla (`DataFrame` de Pandas llamada `df`) con 125 columnas.

### Celda 3: Estadísticas iniciales, limpieza básica y ahorro de memoria RAM
* **Qué hace paso a paso:**
  1. Muestra un resumen estadístico (`df.describe()`) de las columnas numéricas.
  2. Elimina filas que estén 100% repetidas (`df.drop_duplicates()`).
  3. Muestra el Top 10 de columnas con más datos vacíos (nulos).
  4. **Filtro de edad corregido:** Busca la columna de edad (`IDADE`), la convierte a número y filtra solo edades reales entre 0 y 119 años. *(Nota: En el notebook original buscaba `'idade'` en minúsculas y no filtraba; ahora detecta correctamente `'IDADE'` en mayúsculas)*.
  5. **Optimización de RAM:** Reduce el tamaño de los números decimales (`float64` a `float32`), de los números enteros (`int64` a enteros pequeños) y convierte textos repetitivos a tipo `category`. Así la tabla ocupa muy poca memoria RAM.

### Celda 4: Gráficas de diagnóstico de valores nulos (datos faltantes)
* **Qué hace paso a paso:**
  1. Calcula qué porcentaje de datos está vacío en cada columna.
  2. Dibuja un **gráfico de barras horizontal** con las 20 columnas que tienen más datos vacíos (por ejemplo, pruebas moleculares como `HPVDNA`, `P16IHQ`, `RECHER2` que casi no se aplican en pulmón y están vacías en más del 99% de los casos).
  3. Dibuja un **mapa de calor** (`heatmap`) sobre una muestra de 5,000 pacientes para visualizar en color claro dónde faltan datos sin saturar la memoria gráfica.

### Celda 5: Tratamiento controlado de datos nulos (Estándar médico TRIPOD+AI)
* **Qué hace paso a paso:**
  1. **Descarte de columnas inviables:** Identifica todas las columnas que tienen más del **90% de sus datos vacíos** (13 columnas en total) y las elimina, dejando **112 columnas útiles**.
  2. **Relleno de variables categóricas (texto):** En las columnas de texto o categoría donde falta el dato, rellena los huecos con la etiqueta `'DESCONOCIDO'` para no perder al paciente.
  3. **Relleno de variables numéricas:** En las columnas numéricas con huecos, los rellena con la **mediana** de esa columna (se usa la mediana en lugar del promedio para que los valores extremos no distorsionen los datos).
  4. Verifica al final que queden **0 valores nulos** en toda la tabla.

### Celda 6: Anatomía numérica y peligro de desbalance de clases
* **Qué hace paso a paso:**
  1. Dibuja dos gráficos lado a lado para la variable numérica **`IDADE` (Edad)**:
     * Un **Histograma** para ver a qué edad es más frecuente el cáncer de pulmón (concentrado alrededor de los 60-70 años).
     * Un **Diagrama de Caja y Bigotes (Boxplot)** para detectar edades atípicas (pacientes muy jóvenes o muy longevos).
  2. Dibuja un gráfico de barras de conteo (`countplot`) de la variable categórica de estadificación (`ESTADIO`) para observar si hay clases con muchos más pacientes que otras (desbalance de clases).

### Celda 7: Correlación de Spearman enfocada en la variable objetivo (`ULTINFO`)
* **Qué hace paso a paso:**
  1. Crea una copia temporal de la tabla (`df_correlacion`) y transforma todas las columnas de texto/categoría en códigos numéricos.
  2. Calcula la **Correlación de Spearman** de todas las variables contra la columna objetivo **`ULTINFO`** (Estado Vital). Se usa Spearman porque detecta relaciones tanto lineales como no lineales en datos médicos.
  3. Ordena las variables de mayor a menor impacto y grafica el **Top 25 de variables más relacionadas con la supervivencia del paciente**.

### Celda 8: Cruce estratégico de variables clave contra el Estado Vital (`ULTINFO`)
* **Qué hace paso a paso:**
  1. Genera una figura doble para comparar visualmente cómo cambian dos factores críticos según el desenlace del paciente (`ULTINFO`):
     * **Gráfico izquierdo:** Distribución de la **Edad (`IDADE`)** en cada categoría de estado vital.
     * **Gráfico derecho:** Tiempo de espera en días entre el diagnóstico y el inicio del tratamiento (**`DIAGTRAT`**) según el estado vital, usando escala logarítmica (`symlog`) para apreciar mejor las diferencias.

### Celda 9: Limpieza final de tiempos, guardado en archivo `.parquet` y gráfico del Target
* **Qué hace paso a paso:**
  1. Limpia la columna **`DIAGTRAT`** (días entre diagnóstico y tratamiento): convierte a número, elimina valores negativos erróneos (reemplazándolos por la mediana).
  2. **Guardado del dataset limpio:** Guarda la tabla lista y limpia en **`./data/cancer_pulmon_limpio.parquet`**. El formato Parquet comprime los 64,915 pacientes en pocos megabytes y se carga en menos de 1 segundo para cuando entrenemos el modelo de IA. *(Antes intentaba guardarlo en `/content/cancer_pulmon_limpio.parquet`, lo cual fallaba fuera de Colab)*.
  3. Dibuja el gráfico final con la cantidad de pacientes en cada categoría de la variable objetivo **`ULTINFO`**.

---

## 4. Comparativa de tu Computadora frente a la del Profesor

El archivo `especificaciones_mi_maquina.txt` ya tiene el formato técnico que pidió tu profesor. Aquí tienes la explicación sencilla de qué significa cada punto:

* **Sistema Operativo:**
  * **Tu PC:** Windows 11 Home (64 bits).
  * **PC del Profesor:** Ubuntu 24.04.5 LTS (Linux).
  * **Qué implica:** El código nunca debe tener rutas de Windows como `C:\Users\...`. Por eso ya configuramos todo con `os.path.join('./data', ...)` que funciona igual en Windows y en Linux.
* **Procesador (CPU):**
  * **Tu PC:** AMD Ryzen 5 5600GT (6 núcleos físicos y **12 hilos** de trabajo).
  * **PC del Profesor:** Intel Xeon W-2123 (4 núcleos físicos y **8 hilos** de trabajo).
  * **Qué implica:** Tu procesador tiene más hilos que el del profesor. Cuando creemos el script de entrenamiento (`2_train.py`), le pondremos un límite de 4 hilos (`n_jobs=4`) para que nunca ahogue el procesador del profesor.
* **Memoria RAM:**
  * **Tu PC:** 16 GB de RAM.
  * **PC del Profesor:** 62 GB de RAM.
  * **Qué implica:** El profesor tiene casi 4 veces más memoria RAM que tú. Si el código corre bien en tu computadora, jamás superará el límite de memoria del profesor.
* **Tarjeta de Video (GPU):**
  * **Tu PC:** Gráficos integrados AMD Radeon (512 MB, sin tecnología NVIDIA CUDA).
  * **PC del Profesor:** Tarjeta dedicada NVIDIA Quadro P2000 (5 GB de memoria de video, con CUDA 13.0).
  * **Qué implica:** Tu computadora procesa todo con el CPU. Cuando hagamos el script de entrenamiento, lo configuraremos para que funcione en CPU o use la GPU del profesor de forma ligera sin pasar de sus 5 GB.
* **Versión de Python:**
  * **Tu PC:** Python 3.12.10.
  * **PC del Profesor:** Python 3.12.3.
  * **Qué implica:** Ambos tienen Python 3.12, así que no tendrás problemas de incompatibilidad de versiones al instalar librerías.

---

## 5. Resumen del Reglamento para la Entrega Final

Cuando termines de explorar tus datos en el notebook y pasemos a armar el archivo `.zip` final para el profesor (`ApellidoP_ApellidoM_Nombre_ProyectoIA.zip`), recuerda las reglas obligatorias que ya estamos preparando:

1. **Subir el dataset a tu Google Drive:**
   * Subirás el archivo comprimido de datos a tu Google Drive con permiso **"Cualquier persona con el enlace puede verlo (Lector)"** y copiaremos el **ID del enlace**.
2. **Dividir el proyecto en 2 scripts independientes de Python:**
   * **`1_setup_data.py`:** Descargará automáticamente los datos desde tu Google Drive usando `gdown` y los dejará dentro de la carpeta relativa `./data/`.
   * **`2_train.py`:** Leerá los datos desde `./data/`, entrenará el modelo de IA para predecir `ULTINFO` cuidando los límites de RAM/CPU del profesor, y guardará las métricas y el modelo entrenado en `./outputs/`.
3. **Congelar las librerías en `requirements.txt`:**
   * Desde el entorno virtual `venv` que ya creamos en tu carpeta, generaremos el archivo con `pip freeze > requirements.txt` conteniendo únicamente las librerías necesarias.
4. **Empaquetar el `.zip` sin datos:**
   * El `.zip` final solo debe llevar `1_setup_data.py`, `2_train.py`, `requirements.txt` y `README.md` (prohibido meter la carpeta `./data/` con los gigabytes del dataset dentro del `.zip`).
