# Galaxy Morphology: clasificación de galaxias con aprendizaje profundo

> **Documento vivo.** Este README se escribió a medida que avanzaba el código, por lo que conserva el relato histórico de cómo se fue entrenando la red paso a paso. La sección [Ejecución](#ejecución) funciona como manual de uso de cada script; las secciones posteriores cuentan la historia del proyecto y sus resultados; la sección [Limitaciones](#limitaciones) resume lo que los resultados **no** permiten concluir.

## Introducción

Las galaxias tienen distintas formas y estructuras: algunas muestran discos y brazos espirales, mientras que otras se ven lisas o presentan formas más complejas. Clasificar su morfología ayuda a estudiar cómo se forman y evolucionan las galaxias, y cómo se relaciona su estructura con otras propiedades físicas. Hacer esta clasificación a gran escala mediante inspección manual requiere mucho tiempo; por eso resulta útil desarrollar métodos que puedan reconocer patrones en imágenes de forma automática.

## Galaxy Zoo y los datos DECaLS

Galaxy Zoo es un proyecto de ciencia ciudadana en el que voluntarios observan imágenes astronómicas y responden preguntas sobre la morfología de las galaxias. Sus respuestas se agregan como conteos y fracciones de votos. En Galaxy Zoo DECaLS, las preguntas forman un árbol: algunas preguntas posteriores solo se muestran según las respuestas dadas antes. Por ello, una respuesta «no» a una pregunta concreta no siempre significa que la galaxia pertenezca a la categoría opuesta en una clasificación morfológica general.

Este proyecto trabaja con el catálogo de voluntarios GZD-5, `gz_decals_volunteers_5.parquet`, y las imágenes PNG de Galaxy Zoo DECaLS. El identificador `iauname` permite enlazar una fila del catálogo con el nombre de su archivo PNG.

### Descarga de los datos

Los archivos se obtienen del registro de [Galaxy Zoo DECaLS en Zenodo](https://doi.org/10.5281/zenodo.4573248), que incluye el catálogo de clasificaciones, el [esquema de las columnas (`schema.md`)](https://zenodo.org/records/4573248/files/schema.md) y las imágenes en cuatro archivos ZIP. El proyecto usa:

- `gz_decals_volunteers_5.parquet`, con las clasificaciones de voluntarios de la campaña GZD-5;
- `gz_decals_dr5_png_part1.zip` y `gz_decals_dr5_png_part2.zip`, con la primera y segunda parte de las imágenes PNG. Estas dos partes bastan para las primeras etapas del proyecto (línea base, experimentos y CNN v2);
- `gz_decals_dr5_png_part3.zip`, con la tercera parte. Se incorporó más adelante: se usa para el test reservado (`final_test.py`), para el reentrenamiento v2.1 y para `tmp.py`. Sin esta carpeta esos pasos no se pueden ejecutar.

La cuarta parte (`part4`) **no se utiliza todavía**.

Se descargan desde la sección **Files** del registro de Zenodo y se extraen dentro de `data/`, conservando los nombres de carpeta `gz_decals_dr5_png_part1`, `gz_decals_dr5_png_part2` y `gz_decals_dr5_png_part3`. El Parquet se guarda como `data/gz_decals_volunteers_5.parquet`. El catálogo CSV contiene la misma tabla, pero este proyecto usa Parquet para leer solo las columnas necesarias. Las partes 1 y 2 representan aproximadamente la mitad del volumen total de imágenes publicado.

La carpeta local `data/` está excluida de Git mediante `.gitignore`, por lo que las imágenes, catálogos y manifiestos no se suben al repositorio (con la excepción de las figuras pequeñas que ilustran este README). Para reproducir el proyecto, cada persona descarga los archivos desde Zenodo y los coloca en las rutas indicadas arriba.

## Ejecución

Esta sección explica cómo ejecutar cada script, qué valores usa por defecto y qué parámetros se pueden modificar. Los comandos están pensados para **Linux**.

### Requisitos

Dependencias (archivo `requirements.txt`):

```text
pandas
pyarrow
scikit-learn
matplotlib
pillow
torch
```

```bash
pip install -r requirements.txt
```

Notas generales:

- **Ejecuta todos los scripts desde la carpeta raíz del proyecto.** Varios usan rutas relativas (`data/processed/...`) que se resuelven desde el directorio actual.
- No hace falta GPU. Los scripts de entrenamiento usan CUDA automáticamente si está disponible (`--device auto`) y, si no, la CPU.
- `run_experiments.py` solo funciona en sistemas Unix (Linux, macOS), porque usa grupos de procesos (`os.killpg`).
- Los scripts de preparación (`filterdata.py`, `split_data.py`) **se niegan a sobrescribir** archivos existentes. Los scripts de entrenamiento y de evaluación (`train_cnn.py`, `train_cnn_v2.py`, `metrics.py`) **sí sobrescriben** sin avisar sus archivos de salida; para no perder un checkpoint, indica otra ruta con `--model-file` y `--history-file`.

### Estructura de carpetas esperada

```text
galaxy-morphology-classification/
├── data/
│   ├── gz_decals_volunteers_5.parquet
│   ├── gz_decals_dr5_png_part1/
│   ├── gz_decals_dr5_png_part2/
│   ├── gz_decals_dr5_png_part3/      # solo para final_test.py, tmp.py y v2.1
│   └── processed/                    # la crean los scripts
├── filterdata.py
├── split_data.py
├── train_cnn.py
├── train_cnn_v2.py
├── metrics.py
├── final_test.py
├── run_experiments.py
├── verify_png_catalog.py
├── tmp.py
└── requirements.txt
```

### Resumen del flujo

| Orden | Script | Para qué sirve | Entradas principales | Salidas principales |
|---:|---|---|---|---|
| 1 | `filterdata.py` | Une PNG y catálogo y aplica la regla de consenso | Parquet y carpetas `part*` | Manifiesto CSV y dos CSV de auditoría |
| 2 | `split_data.py` | Crea train / validation / test | Manifiesto | `train.csv`, `validation.csv`, `test.csv`, `partition_summary.csv` |
| 3 | `train_cnn.py` | Entrena la CNN original (3 bloques) | `train.csv`, `validation.csv` | Checkpoint `.pt` e historial `.csv` |
| 4 | `metrics.py` | Evalúa uno o dos checkpoints | Checkpoints y particiones | Métricas, matrices de confusión, predicciones |
| 5 | `run_experiments.py` | Compara cambios de una variable sobre la línea base | Línea base ya entrenada | Carpeta por corrida y resumen comparativo |
| 6 | `train_cnn_v2.py` | Entrena la CNN v2 (4 bloques, BatchNorm) | `train.csv`, `validation.csv` | Checkpoint v2 e historial v2 |
| 7 | `final_test.py` | Compara v1 y v2 en un test reservado de part3 | Checkpoints y part3 | Holdout, métricas y resumen comparativo |
| 8 | `split_data.py --test-source-part 3` y `train_cnn_v2.py` | Reentrenamiento v2.1 con las tres partes | Manifiesto de 3 partes | Particiones v2.1 y checkpoint v2.1 |

Scripts auxiliares: `verify_png_catalog.py` (auditoría de PNG sin fila en el catálogo) y `tmp.py` (revisión visual y comparación de conteos).

### `filterdata.py`: manifiesto de galaxias etiquetadas

```bash
python filterdata.py
```

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `--parts` | `1 2` | Partes de imágenes que se incluyen. Valores permitidos: 1, 2 y 3. |
| `--catalog` | `data/gz_decals_volunteers_5.parquet` | Ruta del catálogo Parquet. |
| `--output-file` | `data/processed/gzd5_part1_part2_labeled_manifest.csv` | Si se omite, el nombre se construye según las partes elegidas. |
| `--threshold` | `0.7` | Consenso mínimo para asignar etiqueta; debe ser mayor que 0.5 y menor o igual que 1. |

Ejemplo con las tres partes:

```bash
python filterdata.py --parts 1 2 3 \
  --output-file data/processed/v2_1/gzd5_part1_part2_part3_labeled_manifest.csv
```

- Además del manifiesto, guarda en la misma carpeta dos CSV de auditoría: `<prefijo>_catalog_rows_without_png.csv` y `<prefijo>_png_without_catalog_row.csv`. El prefijo es el nombre del manifiesto sin el sufijo `_labeled_manifest`.
- Una galaxia queda etiquetada si tiene más de 0 votos en la pregunta `has-spiral-arms` y `yes_fraction >= umbral` (etiqueta 1) o `no_fraction >= umbral` (etiqueta 0).
- **No es configurable por línea de comandos:** el mínimo de votos (fijo en más de 0) y las columnas leídas del catálogo.
- Las rutas de imagen se guardan como **rutas absolutas**, de modo que el manifiesto no es portable a otra máquina sin regenerarlo.

### `split_data.py`: particiones de entrenamiento, validación y prueba

```bash
python split_data.py
```

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `--manifest-file` | `data/processed/gzd5_part1_part2_labeled_manifest.csv` | Manifiesto de entrada. |
| `--output-dir` | `data/processed` | Carpeta de salida. |
| `--train-fraction` | `0.70` | Fracción de train en el modo histórico (el test es lo que sobra: 15%). |
| `--validation-fraction` | `0.15` | Fracción del manifiesto completo asignada a validación. |
| `--test-source-part` | sin valor | Solo acepta `3`. Activa el modo «test reservado de part3». |
| `--previous-part3-holdout` | `data/processed/final_test_part3/part3_holdout.csv` | IDs del holdout anterior de part3, que se excluyen del test nuevo. |
| `--test-fraction` | `0.20` | Fracción del pool elegible de part3 que se reserva como test (solo en el modo part3). |
| `--seed` | `42` | Semilla de la partición estratificada. |

Tiene dos modos:

1. **Histórico** (sin `--test-source-part`): partición estratificada 70 / 15 / 15 de todo el manifiesto. En este modo `--test-fraction` y `--previous-part3-holdout` se ignoran.
2. **Test de part3** (`--test-source-part 3`): el test se toma solo de part3, excluyendo los IDs del holdout anterior; validación es el 15% del manifiesto completo y el resto es entrenamiento. En este modo `--train-fraction` se ignora. Requiere que el manifiesto incluya part3 y que exista el archivo del holdout anterior (lo crea `final_test.py`).

```bash
python split_data.py \
  --manifest-file data/processed/v2_1/gzd5_part1_part2_part3_labeled_manifest.csv \
  --output-dir data/processed/v2_1/splits \
  --test-source-part 3 \
  --previous-part3-holdout data/processed/final_test_part3/part3_holdout.csv \
  --test-fraction 0.20 \
  --validation-fraction 0.15
```

Guarda `train.csv`, `validation.csv`, `test.csv` y `partition_summary.csv`; no sobrescribe si ya existen. Verifica que no haya identificadores duplicados ni solapados entre particiones.

### `train_cnn.py` y `train_cnn_v2.py`: entrenamiento

```bash
python train_cnn.py        # CNN original, 3 bloques convolucionales
python train_cnn_v2.py     # CNN v2, 4 bloques con BatchNorm y capa intermedia
```

Ambos scripts aceptan los mismos parámetros y solo difieren en tres valores por defecto:

| Parámetro | `train_cnn.py` | `train_cnn_v2.py` | Descripción |
|---|---|---|---|
| `--train-file` | `data/processed/train.csv` | igual | CSV de entrenamiento. |
| `--validation-file` | `data/processed/validation.csv` | igual | CSV de validación. |
| `--model-file` | `data/processed/models/spiral_arms_cnn.pt` | `data/processed/models/spiral_arms_cnn_v2.pt` | Checkpoint con los mejores pesos. |
| `--history-file` | `data/processed/models/training_history.csv` | `data/processed/models/training_history_v2.csv` | Métricas por época. |
| `--max-epochs` | `10` | `15` | Número máximo de épocas. |
| `--image-size` | `128` | `128` | Lado de la imagen redimensionada (px). |
| `--batch-size` | `32` | `32` | Tamaño de lote. |
| `--patience` | `3` | `3` | Épocas sin mejorar la pérdida de validación antes de detenerse. |
| `--learning-rate` | `0.001` | `0.001` | Tasa de aprendizaje de Adam. |
| `--weight-decay` | `0.0` | `0.0` | Regularización L2. |
| `--seed` | `42` | `42` | Semilla aleatoria. |
| `--num-workers` | `2` | `2` | Procesos de carga de datos. |
| `--device` | `auto` | `auto` | `auto`, `cpu` o `cuda`. |

Ejemplo de entrenamiento v2.1 con las particiones ampliadas:

```bash
python train_cnn_v2.py \
  --train-file data/processed/v2_1/splits/train.csv \
  --validation-file data/processed/v2_1/splits/validation.csv \
  --model-file data/processed/models/spiral_arms_cnn_v2_1.pt \
  --history-file data/processed/models/training_history_v2_1.csv
```

- Los CSV de entrada deben tener las columnas `image_path`, `label`, `class_name` y `has-spiral-arms_total-votes` (las generan `filterdata.py` y `split_data.py`).
- Las etiquetas deben ser enteros consecutivos desde 0, y train y validation deben contener las mismas clases.
- La pérdida es `CrossEntropyLoss` con pesos de clase calculados solo con train. El checkpoint guardado es el de **menor pérdida de validación** (ponderada), no el de mayor F1.
- **No abren `test.csv`.**
- Sobrescriben el checkpoint y el historial si ya existen.
- **Compatibilidad:** `metrics.py` y `final_test.py` solo cargan checkpoints entrenados con `--image-size 128`. Un modelo entrenado con otro tamaño se entrena sin problema, pero esos evaluadores lo rechazan.

### `metrics.py`: evaluación de checkpoints

Tiene tres modos:

```bash
# 1) Por defecto: evalúa la línea base en data/processed/test.csv
python metrics.py

# 2) Compara dos modelos sobre la misma partición (validation por defecto)
python metrics.py --compare --split validation

# 3) Evalúa un solo modelo
python metrics.py --model v2 --split test --model-name v2
```

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `--compare` | desactivado | Compara el baseline y un segundo modelo sobre la misma partición. |
| `--split` | `validation` al comparar; `test` en modo individual | Partición de evaluación: `validation` o `test`. |
| `--test-file` | `data/processed/test.csv` | CSV de test; permite evaluar una partición reservada distinta. |
| `--model` | `baseline` | Modelo del modo individual: `baseline` o `v2` (el valor `v2` también carga checkpoints v2.1). |
| `--model-name` | igual que `--model` | Nombre con el que se registran los resultados del modo individual. |
| `--baseline-model` | `data/processed/models/spiral_arms_cnn.pt` | Checkpoint de la línea base. |
| `--baseline-history` | `data/processed/models/training_history.csv` | Historial de la línea base. |
| `--v2-model` | `data/processed/models/spiral_arms_cnn_v2.pt` | Checkpoint del segundo modelo. |
| `--v2-history` | `data/processed/models/training_history_v2.csv` | Historial del segundo modelo. |
| `--v2-name` | `v2` | Nombre del segundo modelo en una comparación (por ejemplo `v2_1`). |
| `--output-dir` | `data/processed/models/model_comparison_validation` | Carpeta raíz de los artefactos. |

- El modo 1 conserva las rutas históricas de salida: guarda en `data/processed/models/` los archivos `confusion_matrix_test.png`, `training_history.png`, `test_predictions.csv` y `test_classification_report.csv`.
- En los modos 2 y 3 los resultados se guardan en `<output-dir>/<split>/<nombre>/` (matriz de confusión, reporte por clase, predicciones, historial) y un `comparison_summary.csv` o `evaluation_summary.csv`.
- **No son configurables:** la ruta de validación (siempre `data/processed/validation.csv`) y el dispositivo (usa CUDA si está disponible).

Comparación de baseline y v2.1 sobre el test nuevo:

```bash
python metrics.py \
  --compare \
  --split test \
  --test-file data/processed/v2_1/splits/test.csv \
  --baseline-model data/processed/models/spiral_arms_cnn.pt \
  --baseline-history data/processed/models/training_history.csv \
  --v2-model data/processed/models/spiral_arms_cnn_v2_1.pt \
  --v2-history data/processed/models/training_history_v2_1.csv \
  --v2-name v2_1 \
  --output-dir data/processed/v2_1/evaluation
```

### `final_test.py`: test reservado de part3

```bash
python final_test.py
```

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `--baseline-model` | `data/processed/models/spiral_arms_cnn.pt` | Checkpoint de la CNN original. |
| `--v2-model` | `data/processed/models/spiral_arms_cnn_v2.pt` | Checkpoint de la CNN v2. |
| `--output-dir` | `data/processed/final_test_part3` | Carpeta de resultados y del holdout. |
| `--test-fraction` | `0.2` | Fracción de galaxias etiquetadas de part3 que se reserva **la primera vez**. |
| `--seed` | `42` | Semilla de la reserva. |
| `--device` | `auto` | `auto`, `cpu` o `cuda`. |

- La primera ejecución crea `part3_holdout.csv` (estratificado). Las siguientes **reutilizan** ese archivo, así que `--test-fraction` y `--seed` solo importan la primera vez.
- Comprueba que ninguna galaxia de part3 aparezca en los `train.csv`, `validation.csv` y `test.csv` históricos de `data/processed/`; por eso esos archivos deben existir.
- **No son configurables:** el umbral de consenso (0.7), la ruta del Parquet y la carpeta de part3.
- Guarda por modelo `predictions.csv`, `classification_report.csv` y `confusion_matrix.png`, además de `comparison_summary.csv` con el ganador por F1 macro.
- El holdout debe quedar fuera de cualquier reentrenamiento y no se debe usar para ajustar hiperparámetros.

### `run_experiments.py`: experimentos controlados (solo Unix)

```bash
python run_experiments.py
```

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `--max-hours` | `8.0` | Tiempo máximo total de entrenamiento, en horas. Debe ser mayor que 0. |
| `--output-dir` | `data/processed/experiments` | Carpeta raíz; cada ejecución crea una subcarpeta `AAAAMMDD_HHMMSS`. |

El script parte de la línea base ya entrenada (la copia como `baseline_reference`, sin reentrenarla) y lanza `train_cnn.py` una vez por experimento, cambiando **una sola variable** por corrida. Necesita que existan `data/processed/train.csv`, `validation.csv`, `models/spiral_arms_cnn.pt` y `models/training_history.csv`. Nunca abre `test.csv`.

La configuración de referencia (`BASELINE`) y la lista de experimentos (`EXPERIMENTS`) se editan **dentro del archivo**, no por línea de comandos:

| Ajuste de la configuración de referencia | Valor |
|---|---|
| `image_size` | `128` |
| `batch_size` | `32` |
| `max_epochs` | `10` |
| `patience` | `3` |
| `learning_rate` | `0.001` |
| `weight_decay` | `0.0` |
| `min_votes` | `1` |
| `seed` | `42` |
| `num_workers` | `2` |
| `device` | `cpu` |

| Experimento | Cambio respecto a la referencia | Estado |
|---|---|---|
| `learning_rate_0p0003` | `learning_rate = 0.0003` | Ejecutado (ver [Comparación de experimentos](#comparación-de-experimentos)) |
| `weight_decay_0p0001` | `weight_decay = 0.0001` | Definido; **aún sin ejecutar ni reportar** |
| `minimum_votes_5` | `min_votes = 5` (solo filtra train) | Ejecutado |
| `image_size_224` | `image_size = 224` | Definido; **aún sin ejecutar ni reportar** |

- Los cuatro experimentos están activos en `EXPERIMENTS`. Los dos marcados como pendientes **se pueden correr simplemente ejecutando el script**; sus resultados se añadirán a este README cuando existan.
- Cada ejecución lanza **todos** los experimentos activos en orden, incluidos los dos que ya se realizaron. Para no repetirlos, comenta sus líneas en `EXPERIMENTS` antes de ejecutar.
- Si se agota `--max-hours`, el experimento en curso se detiene (estado `time_limit`) y los restantes se omiten (`skipped_time_budget`). El experimento de imagen 224 va al final porque se espera que sea el más lento en CPU.
- Cada corrida guarda `config.json`, `train.csv`, `validation.csv`, `model.pt`, `training_history.csv`, su gráfica y `logs/train.log`; en la raíz de la ejecución queda `experiments_summary.csv`.
- Un checkpoint entrenado con `image_size_224` no podrá evaluarse con `metrics.py` (ver nota de compatibilidad en la sección de entrenamiento).

### `verify_png_catalog.py` y `tmp.py`: scripts auxiliares

```bash
python verify_png_catalog.py
python tmp.py
```

Ninguno recibe parámetros por línea de comandos; sus rutas y constantes están en el propio archivo.

- **`verify_png_catalog.py`** solo lee: cuenta, en las carpetas `part1` y `part2`, los PNG cuyo identificador no está en el Parquet y suma su tamaño en disco. Para incluir part3, añade esa carpeta a la constante `IMAGE_DIRS`.
- **`tmp.py`** imprime el cruce del Parquet con las tres partes, compara conteos, clases y votos frente a `data/processed/train.csv`, y guarda una cuadrícula de ejemplos de validación en `data/sample_images/validation_sample.png`. Necesita `train.csv`, `validation.csv` y las tres carpetas de imágenes. Se pueden editar en el archivo `SAMPLES_PER_CLASS` (4), `RANDOM_SEED` (42) y `CONSENSUS_THRESHOLD` (0.7).

## Objetivo inicial

El primer objetivo es entrenar un clasificador binario que prediga si en la imagen se observan brazos espirales. Esta tarea se basa en la pregunta `has-spiral-arms` del catálogo. Es un primer acercamiento a la clasificación morfológica y **no equivale todavía a clasificar todas las galaxias como «espirales» o «elípticas»**.

Para reducir la ambigüedad de las etiquetas, se conservan los objetos con consenso alto de voluntarios:

- `has-spiral-arms_yes_fraction >= 0.7`: etiqueta 1, brazos espirales observados.
- `has-spiral-arms_no_fraction >= 0.7`: etiqueta 0, brazos espirales no observados.
- Los casos restantes y los objetos sin votos para esa pregunta se excluyen del conjunto etiquetado.

El umbral 0.7 es una decisión inicial del proyecto; se podrá comparar con otros umbrales más adelante. Las preguntas del árbol son condicionales, así que la clase 0 debe entenderse como «no se observaron brazos» entre las galaxias para las que se respondió esa pregunta, no como una etiqueta universal de galaxia no espiral.

## Enfoque con CNN, por etapas

Una red neuronal convolucional (CNN) aprende patrones directamente de las imágenes. En las primeras capas puede responder a contrastes y bordes; en capas posteriores combina esos patrones para reconocer estructuras más amplias. Se entrenará con imágenes como entradas y las etiquetas derivadas de los votos como respuestas objetivo. Las imágenes se procesarán por lotes, no es necesario cargarlas todas en memoria al mismo tiempo.

El problema se abordará gradualmente:

1. Preparar y comprobar el emparejamiento entre PNG y catálogo mediante `iauname`.
2. Entrenar un primer clasificador binario para la presencia visible de brazos espirales.
3. Evaluar el modelo con imágenes etiquetadas reservadas para prueba.
4. Cuando el flujo inicial funcione, estudiar etiquetas alternativas o más clases morfológicas y considerar la estructura jerárquica del árbol.

**Datos usados por etapa.** La etapa inicial (línea base, experimentos y CNN v2) usa únicamente `gz_decals_dr5_png_part1` y `gz_decals_dr5_png_part2`, aproximadamente la mitad del volumen publicado de imágenes PNG; esto permitió construir y evaluar un primer prototipo. Más adelante se incorporó `gz_decals_dr5_png_part3`, primero como test reservado para comparar v1 y v2 y después como parte del reentrenamiento v2.1 (ver [Selección de la v2 y ampliación de datos](#selección-de-la-v2-y-ampliación-de-datos)). La parte 4 aún no se utiliza. Solo pueden usarse para aprendizaje supervisado las imágenes que encuentren una fila correspondiente en el catálogo y tengan una etiqueta de consenso según la regla definida.

## Preparación de datos

El script `filterdata.py` realiza este primer procesamiento:

- lee del Parquet solo el identificador, el total de votos y las fracciones de respuestas «sí» y «no»;
- recorre las carpetas de imágenes de las partes elegidas (por defecto, 1 y 2) y las enlaza por `iauname`;
- aplica el umbral de consenso 0.7 y omite casos ambiguos o sin votos;
- guarda un manifiesto con la ruta de imagen, etiqueta y datos de votos, además de listas de identificadores sin correspondencia.

```bash
python filterdata.py
```

El manifiesto y los reportes se guardan en `data/processed/`. Antes de entrenar se revisarán los conteos de clases y ejemplos de imágenes para comprobar la calidad del emparejamiento y de las etiquetas.

### Partición para entrenamiento, validación y prueba

El script `split_data.py` lee el manifiesto y crea tres particiones con las mismas columnas y rutas de imagen. La división es estratificada por `label`, para conservar proporciones similares de las clases en cada grupo, y usa una semilla fija (`42`) para que el resultado sea reproducible. Las imágenes no se copian ni se mueven: cada CSV contiene las rutas de las imágenes originales.

- `train.csv` (70%): ejemplos usados para ajustar los pesos de la CNN.
- `validation.csv` (15%): ejemplos para revisar el aprendizaje y elegir ajustes.
- `test.csv` (15%): conjunto reservado para la evaluación final.

Antes de guardar las particiones, el script comprueba que los identificadores no estén duplicados, que las etiquetas sean 0 o 1 y que las rutas de imagen existan. Imprime los conteos por clase y por partición para poder revisar el resultado.

```bash
python split_data.py
```

Los tres CSV se guardan en `data/processed/`. El conjunto de prueba debe mantenerse apartado durante el entrenamiento y la selección de ajustes.

### Revisión visual de las etiquetas

Antes de entrenar, conviene mirar ejemplos reales de ambas clases. El archivo `tmp.py` toma cuatro galaxias al azar de cada clase en `validation.csv` con una semilla fija y genera una cuadrícula horizontal de dos filas por cuatro columnas. Cada imagen muestra su identificador y la fracción de consenso. Además, el script imprime el cruce del catálogo Parquet con las imágenes de las partes 1, 2 y 3, y compara los conteos, las clases y los votos disponibles.

```bash
python tmp.py
```

La figura se guarda en `data/sample_images/validation_sample.png`. La cuadrícula sirve para comprobar las rutas y entender qué aspecto tienen las muestras, no demuestra por sí sola que cada etiqueta sea correcta. Las etiquetas representan el consenso de voluntarios y la pregunta de Galaxy Zoo se refiere a brazos espirales observados.

La cuadrícula también hace visible una limitación de la regla actual: algunas galaxias pueden tener una fracción de consenso alta basada en muy pocos votos. Un consenso de 1.00 con un solo voto no ofrece la misma evidencia que 1.00 con muchos votos. En esta primera versión se exige consenso de 0.7 y al menos un voto, pero todavía no se fija un mínimo mayor de respuestas. Antes de entrenar conviene comparar los conteos y las etiquetas al imponer un mínimo de votos para esta pregunta. Esa decisión debe documentarse porque cambia el conjunto de entrenamiento (véase [Comparación de experimentos](#comparación-de-experimentos)).

![Muestras de validación de ambas clases](data/sample_images/validation_sample.png)

<!---->

### Primer entrenamiento de la CNN

El script `train_cnn.py` es una CNN de referencia escrita en PyTorch, que se ejecuta como:

```bash
python train_cnn.py
```

El flujo dentro del script es explícito:

1. Lee `train.csv` y `validation.csv`, comprueba etiquetas y rutas, y no abre `test.csv`.
2. `GalaxyDataset` abre cada PNG cuando se necesita, lo convierte a RGB, lo redimensiona a 128 × 128 y representa los píxeles como números entre 0 y 1. `DataLoader` agrupa esos ejemplos en lotes de 32 para evitar cargar todas las imágenes en memoria.
3. `GalaxyCNN` aplica tres bloques convolucionales. Las convoluciones aprenden patrones locales; ReLU introduce no linealidad; MaxPool reduce el tamaño espacial y la capa final produce un puntaje por clase. El número de salidas se obtiene de las etiquetas, lo que permite ampliar el clasificador a más clases codificadas como enteros consecutivos.
4. `CrossEntropyLoss` compara los puntajes con las etiquetas. Usa pesos de clase calculados solo con entrenamiento para compensar el desbalance actual. Adam ajusta los pesos mediante retropropagación.
5. Al final de cada época calcula métricas de entrenamiento y validación. La pérdida de validación elige qué pesos guardar; si deja de mejorar durante tres épocas, se detiene el entrenamiento.
6. Guarda los mejores pesos en `data/processed/models/spiral_arms_cnn.pt` y las métricas por época en `training_history.csv`. El conjunto de prueba queda reservado para una evaluación posterior.

El primer ajuste usa imágenes de 128 × 128, hasta 10 épocas y semilla 42. Es una configuración inicial para aprender y verificar el flujo. Este script no aplica aumentos de datos ni usa pesos preentrenados, para que el primer experimento sea más fácil de interpretar.

### Interpretación del primer entrenamiento

El primer entrenamiento terminó las 10 épocas configuradas en CPU. Se usaron 51,846 galaxias para entrenamiento y 11,110 para validación. El conjunto de entrenamiento está desbalanceado: 31,837 imágenes pertenecen a `spiral_arms_no` y 20,009 a `spiral_arms_yes`. La función de pérdida compensó este desbalance con pesos de clase calculados a partir de entrenamiento.

La exactitud de validación osciló entre 0.678 y 0.769. El mejor F1 macro de validación fue 0.760 en la época 7; el F1 macro de la época 10 fue 0.751. La pérdida de validación más baja se obtuvo en la época 10 (0.4742), por lo que esos son los pesos guardados en `spiral_arms_cnn.pt`: el criterio de guardado es la pérdida de validación, no el F1 macro. La exactitud de entrenamiento en esa época fue 0.763 y la de validación 0.754. Estas cifras muestran un primer resultado moderado; por sí solas no permiten saber qué clase es más difícil de reconocer. Para eso se revisarán las métricas por clase y la matriz de confusión.

**Sobre las épocas.** Dos detalles importan para interpretar todo lo que sigue. Primero, la mejor pérdida de validación apareció en la **última** época permitida (la 10 de 10): la parada temprana no se activó, así que el entrenamiento terminó por el límite de épocas y no porque el modelo hubiera dejado de mejorar. Segundo, la exactitud de entrenamiento (0.763) y la de validación (0.754) son casi iguales; eso es un patrón de **subajuste** (el modelo aún no aprende todo lo que podría), no de sobreajuste. Por eso, esta línea base no debe tomarse como el máximo que esa arquitectura puede dar: con más épocas probablemente habría seguido mejorando.

## Evaluación inicial en el conjunto de prueba y gráficas

El script `metrics.py` cargó el checkpoint de menor pérdida de validación y generó predicciones para `test.csv`. Calculó exactitud, exactitud balanceada, F1 macro y métricas por clase; también guardó la matriz de confusión y las gráficas del entrenamiento.

```bash
python metrics.py
```

### Resultados de la evaluación inicial

En el conjunto de prueba, el modelo clasificó correctamente 8,466 de 11,110 galaxias, con una exactitud aproximada de 76.2 %. Reconoció el 71.7 % de las galaxias `spiral_arms_no` y el 83.3 % de las `spiral_arms_yes`; los errores más frecuentes fueron galaxias sin brazos espirales predichas como positivas.

La pérdida de entrenamiento y validación descendió durante las 10 épocas. La exactitud y el F1 macro de ambas particiones terminaron alrededor de 0.75 y se mantuvieron próximos, sin una separación creciente visible.

![Matriz de confusión del conjunto de prueba](data/processed/models/confusion_matrix_test.png)

![Historial de entrenamiento y validación](data/processed/models/training_history.png)

El conjunto de prueba ya se consultó para esta evaluación inicial. Los experimentos nuevos se compararán con validación; para medir imparcialmente el modelo elegido después de esos ajustes, se deberá reservar un test nuevo que no intervenga en la selección.

## Comparación de experimentos

`run_experiments.py` define cuatro experimentos de una variable (ver [Ejecución](#run_experimentspy-experimentos-controlados-solo-unix)). Hasta ahora **se ejecutaron dos**, y solo esos tienen resultados aquí: reducir la tasa de aprendizaje de 0.001 a 0.0003 y exigir al menos cinco votos para los ejemplos de entrenamiento. Se mantuvieron la arquitectura, el tamaño de imagen (128 × 128), la semilla y la partición de validación. En el segundo experimento el filtro redujo el entrenamiento de 51,846 a 16,887 galaxias; la validación permaneció en 11,110. Ninguna de estas corridas utilizó `test.csv`.

Los otros dos experimentos definidos (`weight_decay_0p0001`, regularización L2 de 0.0001, e `image_size_224`, imágenes de 224 × 224) **aún no se han ejecutado**; se pueden correr con `python run_experiments.py` y sus resultados se añadirán aquí.

La tabla reporta las métricas de la época con menor pérdida de validación, que es el criterio usado para guardar el checkpoint.

| Modelo | Épocas completadas | Mejor época | Pérdida val. | Exactitud val. | Exactitud balanceada | F1 macro val. |
|---|---:|---:|---:|---:|---:|---:|
| Línea base: LR 0.001, mínimo 1 voto | 10/10 | 10 | **0.4742** | **0.7543** | **0.7667** | **0.7507** |
| LR 0.0003 | 10/10 | 8 | 0.5037 | 0.7371 | 0.7568 | 0.7351 |
| Mínimo 5 votos | 4/10* | 1 | 0.5793 | 0.6848 | 0.7116 | 0.6842 |

\* El experimento de cinco votos terminó mediante parada temprana después de cuatro épocas; se guardaron los pesos de la primera, que tuvo la menor pérdida de validación.

<table>
  <thead>
    <tr>
      <th align="center" width="33%">Línea base (LR 0.001, mínimo 1 voto)</th>
      <th align="center" width="33%">LR 0.0003</th>
      <th align="center" width="33%">Mínimo 5 votos</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="data/processed/models/training_history.png" alt="Historial de entrenamiento de la línea base" width="100%"></td>
      <td align="center"><img src="data/processed/experiments/20261130_014352/learning_rate_0p0003/training_history.png" alt="Historial del experimento con tasa de aprendizaje 0.0003" width="100%"></td>
      <td align="center"><img src="data/processed/experiments/20261130_112631/minimum_votes_5/training_history.png" alt="Historial del experimento con mínimo de cinco votos" width="100%"></td>
    </tr>
  </tbody>
</table>

Los resúmenes, configuraciones e historiales están en `data/processed/experiments/20261130_014352/` y `data/processed/experiments/20261130_112631/`.

### Interpretación y conclusión

La línea base obtuvo el mejor resultado de validación. Reducir la tasa de aprendizaje disminuyó el F1 macro en alrededor de 0.016 (1.6 puntos porcentuales, de 0.7507 a 0.7351), así que este cambio no mejoró la clasificación con la configuración probada. Exigir cinco votos produjo una caída mayor: el F1 macro bajó 0.0665 (6.65 puntos porcentuales), hasta 0.6842, y la exactitud balanceada pasó de 0.7667 a 0.7116.

**Sobre la tasa de aprendizaje.** La corrida con LR 0.0003 alcanzó su mejor pérdida en la época 8 y las épocas 9 y 10 no la mejoraron, pero terminó por el límite de 10 épocas y no por parada temprana. Con una tasa más baja el entrenamiento avanza más despacio, y la línea base misma no había convergido a las 10 épocas. Por eso este resultado dice que, **con 10 épocas**, la tasa menor no ayuda; no demuestra que sea peor con un presupuesto mayor. Además, es una sola semilla, y una diferencia de 1 a 2 puntos porcentuales no es concluyente.

**Sobre el experimento de cinco votos.** Este experimento cambió varias cosas a la vez, y por eso su resultado no permite concluir si «más votos» mejora o empeora las etiquetas:

1. **Tamaño del entrenamiento:** bajó de 51,846 a 16,887 galaxias (alrededor de un tercio).
2. **Dificultad y composición de los ejemplos:** la cantidad de votos de esta pregunta depende del árbol; solo la responden los voluntarios que antes indicaron que la galaxia tiene rasgos o disco. Las galaxias con pocos votos son, por tanto, aquellas para las que pocos voluntarios llegaron a esta pregunta. Los votos están muy ligados a la clase (en el pool de partes 1 y 2, la media es de 3.6 para `spiral_arms_no` y de 12.6 para `spiral_arms_yes`, con medianas de 2 y 4), así que el filtro probablemente quita sobre todo ejemplos de la clase 0.
3. **Balance de clases:** si el filtro quita sobre todo clase 0, el balance del entrenamiento cambia, y los pesos de clase se recalculan sobre esa nueva proporción, mientras que la validación sigue con la proporción original. Es decir, entrenamiento y validación dejaron de tener la misma distribución.

Los puntos 2 y 3 son **hipótesis no verificadas**: aún no se han registrado en este README los conteos por clase del entrenamiento filtrado. Se pueden comprobar con:

```bash
python -c "import pandas as pd; t = pd.read_csv('data/processed/experiments/20261130_112631/minimum_votes_5/train.csv'); print(t['class_name'].value_counts(normalize=True))"
```

La inestabilidad entre épocas es coherente con esa lectura: la mejor pérdida de validación apareció en la primera época, aumentó con fuerza en las dos siguientes y volvió a acercarse al mejor valor en la cuarta. Esto sugiere que, con la receta actual, el modelo no generalizó bien desde el subconjunto reducido a la validación completa, pero no demuestra que los votos adicionales sean perjudiciales en general. Para probar esa hipótesis haría falta controlar el tamaño del entrenamiento (por ejemplo, comparar contra un subconjunto aleatorio del mismo tamaño), reportar el balance de clases y evaluar el filtro también sobre una validación definida de manera coherente.

Entre estos tres modelos, la línea base sigue siendo la opción más sólida. La corrida de 5 votos sirve como comparación exploratoria, no como reemplazo de la línea base. Estas métricas son de validación y no reemplazan una evaluación final independiente; la prueba original ya se usó para evaluar la línea base.

## Segunda versión: CNN con cuatro bloques convolucionales

El archivo `train_cnn_v2.py` se creó como una copia independiente de `train_cnn.py`. Conserva el conjunto de datos, el preprocesamiento de imágenes a 128 × 128 RGB, los lotes de 32, la pérdida con pesos de clase, Adam, la tasa de aprendizaje 0.001, la semilla 42 y la parada temprana basada en la pérdida de validación. Los resultados se guardan por separado en `spiral_arms_cnn_v2.pt` y `training_history_v2.csv`; el checkpoint identifica la arquitectura como `cnn_4blocks_bn_v2`.

El cambio principal fue aumentar la capacidad de la red para aprender patrones visuales en varias escalas. La CNN original tiene tres bloques convolucionales con 16, 32 y 64 canales. La v2 usa cuatro bloques con 16, 32, 64 y 128 canales; cada bloque aplica convolución 3 × 3, BatchNorm, ReLU y MaxPool. Después usa agrupación adaptativa y una cabeza clasificadora con una capa intermedia de 64 unidades y dropout de 0.3, antes de producir los puntajes de las dos clases. Esta arquitectura tiene 106,066 parámetros entrenables para la clasificación binaria. El objetivo fue comprobar si una red con mayor capacidad y una cabeza intermedia podía mejorar la detección de estructuras espirales.

**Presupuesto de entrenamiento: una diferencia a tener presente.** Las dos redes no tuvieron el mismo presupuesto de épocas:

| Modelo | Máximo de épocas | Épocas completadas | Mejor época (menor pérdida de validación) | Cómo terminó |
|---|---:|---:|---:|---|
| CNN original (v1) | 10 | 10 | 10 | Por el límite de épocas |
| CNN v2 | 15 | 9 | 6 | Parada temprana (paciencia 3) |

La v1 aún estaba mejorando cuando terminó, mientras que la v2 sí llegó a converger. Además, la v2 cambia varios componentes a la vez (cuarto bloque, BatchNorm y capa intermedia), y BatchNorm por sí sola suele acelerar y estabilizar el entrenamiento. Por eso, esta comparación mide el efecto del conjunto completo de cambios **más** la diferencia de presupuesto de entrenamiento, y no permite atribuir la mejora a un componente individual ni separar «mayor capacidad» de «más tiempo de entrenamiento». Para aislarlo, queda pendiente reentrenar la v1 con el mismo máximo de épocas (`python train_cnn.py --max-epochs 15` con otra ruta de salida).

El checkpoint v2 seleccionado fue el de la época 6, que tuvo la menor pérdida de validación (0.4011); las épocas 7, 8 y 9 no la mejoraron. El entrenamiento no usó `test.csv`.

## Comparación de la CNN v2 con la línea base

`metrics.py` puede cargar los dos checkpoints y sus historiales, reconocer la arquitectura guardada en cada checkpoint y producir matrices de confusión, reportes por clase y curvas de entrenamiento en carpetas separadas. La comparación se hizo sobre las mismas 11,110 filas de `validation.csv` para ambos modelos:

```bash
python metrics.py --compare --split validation
```

| Modelo | Exactitud | Exactitud balanceada | F1 macro |
|---|---:|---:|---:|
| CNN original: tres bloques | 0.7543 | 0.7667 | 0.7507 |
| CNN v2: cuatro bloques y cabeza intermedia | **0.8177** | **0.8148** | **0.8102** |

En esta validación, la v2 aumentó el F1 macro en 0.0596 (5.96 puntos porcentuales) y la exactitud en 0.0635 (6.35 puntos porcentuales). El F1 por clase también subió: de 0.7807 a 0.8480 para `spiral_arms_no` y de 0.7206 a 0.7725 para `spiral_arms_yes`. El recall de `spiral_arms_yes` bajó levemente, de 0.8211 a 0.8018, mientras su precisión aumentó de 0.6420 a 0.7453.

Los resultados favorecen a la v2 como candidata según validación (con la salvedad del presupuesto de épocas descrita arriba). No son una evaluación final independiente: el `test.csv` actual ya se usó para evaluar la CNN original y no se empleó para esta comparación. Para informar el desempeño final de la v2 se debe reservar un conjunto de prueba nuevo, no usado para entrenar ni seleccionar modelos.

### Matrices de confusión en validación

<table>
  <thead>
    <tr>
      <th align="center" width="50%">CNN original (v1)</th>
      <th align="center" width="50%">CNN v2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="data/processed/models/model_comparison_validation/validation/baseline/confusion_matrix.png" alt="Matriz de confusión de la CNN original en validación" width="100%"></td>
      <td align="center"><img src="data/processed/models/model_comparison_validation/validation/v2/confusion_matrix.png" alt="Matriz de confusión de la CNN v2 en validación" width="100%"></td>
    </tr>
  </tbody>
</table>

### Historiales de entrenamiento

<table>
  <thead>
    <tr>
      <th align="center" width="50%">CNN original (v1)</th>
      <th align="center" width="50%">CNN v2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="data/processed/models/model_comparison_validation/validation/baseline/training_history.png" alt="Historial de entrenamiento de la CNN original" width="100%"></td>
      <td align="center"><img src="data/processed/models/model_comparison_validation/validation/v2/training_history.png" alt="Historial de entrenamiento de la CNN v2" width="100%"></td>
    </tr>
  </tbody>
</table>

El resumen numérico, los reportes por clase y las predicciones están en `data/processed/models/model_comparison_validation/validation/`.

## Comparación de v1 y v2 con datos reservados de la parte 3

Para comparar los checkpoints existentes fuera de los datos de partes 1 y 2, `final_test.py` reservó de forma estratificada 9,419 galaxias etiquetadas de la parte 3: 5,829 `spiral_arms_no` y 3,590 `spiral_arms_yes`. Ambos modelos se evaluaron sobre exactamente las mismas imágenes.

```bash
python final_test.py
```

| Modelo | Exactitud | Exactitud balanceada | F1 macro | F1 `spiral_arms_no` | F1 `spiral_arms_yes` |
|---|---:|---:|---:|---:|---:|
| CNN original (v1) | 0.7536 | 0.7720 | 0.7508 | 0.7772 | 0.7244 |
| CNN de cuatro bloques (v2) | **0.8170** | **0.8165** | **0.8096** | **0.8470** | **0.7723** |

Los aciertos, desglosados por etiqueta real, muestran dónde se produce la diferencia:

| Etiqueta real | CNN v1: aciertos | CNN v2: aciertos | Diferencia v2 − v1 |
|---|---:|---:|---:|
| `spiral_arms_no` | 4,048 / 5,829 (69.45%) | **4,771 / 5,829 (81.85%)** | **+723** |
| `spiral_arms_yes` | **3,050 / 3,590 (84.96%)** | 2,924 / 3,590 (81.45%) | −126 |
| **Total** | 7,098 / 9,419 (75.36%) | **7,695 / 9,419 (81.70%)** | **+597** |

La v2 acierta 597 galaxias más en total, aunque la v1 acierta 126 más de las que sí tienen brazos espirales. La ventaja global de v2 se debe a que acierta 723 galaxias más de la clase `spiral_arms_no`; por eso, la elección favorece a v2 según exactitud balanceada y F1 macro, pero depende del costo que se asigne a cada tipo de error.

En esta comparación, la v2 mejora el F1 macro en 5.89 puntos porcentuales y la exactitud en 6.34 puntos. También aumenta el F1 de ambas clases. Para `spiral_arms_yes`, el recall baja de 0.8496 a 0.8145, mientras la precisión sube de 0.6313 a 0.7343; para `spiral_arms_no`, el recall mejora de 0.6945 a 0.8185. En conjunto, la v2 ofrece el mejor equilibrio entre las clases según F1 macro y exactitud balanceada.

### Matrices de confusión en el segmento reservado de part3

<table>
  <thead>
    <tr>
      <th align="center" width="50%">CNN original (v1)</th>
      <th align="center" width="50%">CNN v2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="data/processed/final_test_part3/baseline_v1/confusion_matrix.png" alt="Matriz de confusión de la CNN original en el test de part3" width="100%"></td>
      <td align="center"><img src="data/processed/final_test_part3/cnn_v2/confusion_matrix.png" alt="Matriz de confusión de la CNN v2 en el test de part3" width="100%"></td>
    </tr>
  </tbody>
</table>

Los reportes por clase, las predicciones y el resumen están en `data/processed/final_test_part3/`. El archivo `part3_holdout.csv` identifica las galaxias reservadas y debe quedar fuera de cualquier reentrenamiento.

## Selección de la v2 y ampliación de datos

La CNN v2 se elige para la siguiente etapa porque superó a la original tanto en validación como en el segmento reservado de la parte 3. En validación, el F1 macro fue 0.8102 frente a 0.7507; en part3 fue 0.8096 frente a 0.7508. La comparación de part3 corresponde a los checkpoints actuales y no mide aún el rendimiento de la v2 reentrenada con el pool ampliado.

El cruce de las imágenes de las tres partes con el catálogo Parquet encontró 272,725 identificadores PNG únicos. De ellos, 216,362 coinciden con el catálogo; 56,363 no tienen registro y 95,201 coincidencias no tienen una etiqueta que cumpla el criterio del proyecto (más de 0 votos y consenso ≥ 0.7). El pool supervisado resultante contiene 121,161 galaxias etiquetadas. La causa de que 56,363 PNG no tengan fila en este catálogo no se ha verificado (`verify_png_catalog.py` permite cuantificarlo), y las 95,201 coincidencias sin etiqueta mezclan galaxias sin votos en la pregunta con galaxias de consenso ambiguo; todavía no se han separado.

| Conjunto | `spiral_arms_no` | `spiral_arms_yes` | Total | Proporción no / sí |
|---|---:|---:|---:|---:|
| `train.csv` histórico (partes 1 y 2) | 31,837 | 20,009 | 51,846 | 61.41% / 38.59% |
| Pool etiquetado completo (partes 1 y 2) | 45,482 | 28,584 | 74,066 | 61.41% / 38.59% |
| Aporte etiquetado de la parte 3 | 29,143 | 17,952 | 47,095 | 61.88% / 38.12% |
| Pool etiquetado completo (partes 1, 2 y 3) | 74,625 | 46,536 | 121,161 | 61.59% / 38.41% |

La parte 3 aporta 47,095 ejemplos etiquetados: el pool completo crece un 63.6% frente a las partes 1 y 2. Ambas clases aumentan en proporciones similares (+64.08% para `spiral_arms_no` y +62.80% para `spiral_arms_yes`), por lo que el balance de clases cambia poco: la proporción de `spiral_arms_no` sube 0.18 puntos porcentuales. El aumento ofrece más ejemplos para entrenar la v2 sin alterar sustancialmente la composición de clases.

En el pool combinado, el promedio de votos por galaxia es algo menor que en el pool anterior: pasa de 3.617 a 3.379 para `spiral_arms_no` y de 12.641 a 11.855 para `spiral_arms_yes`. La mediana se mantiene en 2 y 4 votos, respectivamente, y el consenso medio permanece cercano (0.973→0.975 y 0.949→0.950). Por tanto, la nueva muestra conserva un nivel de consenso similar bajo el filtro aplicado, aunque incorpora ejemplos con menos votos en promedio.

### Reentrenamiento de la CNN v2.1 con las tres partes

La CNN v2.1 conserva la arquitectura de cuatro bloques de la v2 y se entrenó con las galaxias etiquetadas de part1, part2 y part3. Las 9,419 galaxias del holdout anterior se incorporaron a train o validation. Para la evaluación final se reservó un segmento nuevo y estratificado de part3, excluyendo esos identificadores ya evaluados. Ese test no intervino en el entrenamiento ni en la selección del checkpoint. La validación corresponde al 15% del manifiesto y el test al 20% del pool elegible de part3 restante.

Los scripts de preparación rechazan escribir sobre archivos existentes. El manifiesto y las particiones se guardan bajo `data/processed/v2_1/`, sin cambiar los CSV de la línea base:

```bash
python filterdata.py \
  --parts 1 2 3 \
  --output-file data/processed/v2_1/gzd5_part1_part2_part3_labeled_manifest.csv

python split_data.py \
  --manifest-file data/processed/v2_1/gzd5_part1_part2_part3_labeled_manifest.csv \
  --output-dir data/processed/v2_1/splits \
  --test-source-part 3 \
  --previous-part3-holdout data/processed/final_test_part3/part3_holdout.csv \
  --test-fraction 0.20 \
  --validation-fraction 0.15
```

El checkpoint y el historial también tendrán nombres propios. `train_cnn_v2.py` usa las rutas indicadas por los argumentos y no abre el archivo de test:

```bash
python train_cnn_v2.py \
  --train-file data/processed/v2_1/splits/train.csv \
  --validation-file data/processed/v2_1/splits/validation.csv \
  --model-file data/processed/models/spiral_arms_cnn_v2_1.pt \
  --history-file data/processed/models/training_history_v2_1.csv
```

El test quedó en `data/processed/v2_1/splits/test.csv`. Para comparar el baseline y v2.1 sobre las mismas imágenes y guardar las métricas, matrices, predicciones e historiales, se usó:

```bash
python metrics.py \
  --compare \
  --split test \
  --test-file data/processed/v2_1/splits/test.csv \
  --baseline-model data/processed/models/spiral_arms_cnn.pt \
  --baseline-history data/processed/models/training_history.csv \
  --v2-model data/processed/models/spiral_arms_cnn_v2_1.pt \
  --v2-history data/processed/models/training_history_v2_1.csv \
  --v2-name v2_1 \
  --output-dir data/processed/v2_1/evaluation
```

#### Particiones y entrenamiento

El manifiesto combinó 121,161 galaxias: 74,625 `spiral_arms_no` y 46,536 `spiral_arms_yes`. La partición estratificada reservó 95,450 para entrenamiento, 18,175 para validación y 7,536 para el test final. Este último contiene solo imágenes de part3 y no se cruza con el holdout anterior.

| Partición | `spiral_arms_no` | `spiral_arms_yes` | Total |
|---|---:|---:|---:|
| Entrenamiento | 58,771 | 36,679 | 95,450 |
| Validación | 11,191 | 6,984 | 18,175 |
| Test nuevo de part3 | 4,663 | 2,873 | 7,536 |

Se entrenó en CPU con imágenes RGB de 128 × 128, lotes de 32, tasa de aprendizaje 0.001, weight decay 0, semilla 42 y un máximo de 15 épocas. La parada temprana mantuvo paciencia 3 y vigiló la pérdida de validación. La pérdida más baja apareció en la época 5 (0.3829); tras tres épocas sin mejorar, el entrenamiento terminó en la época 8. Se conservaron los pesos de la época 5, con exactitud de validación 0.8204 y F1 macro 0.8151. La parada temprana no descartó esos pesos: el checkpoint guardado corresponde a la mejor pérdida de validación.

<p align="center">
  <img src="data/processed/v2_1/evaluation/test/v2_1/training_history.png" alt="Historial de entrenamiento de la CNN v2.1" width="100%">
</p>

Las curvas muestran que la pérdida de entrenamiento disminuyó de forma constante. La pérdida y las métricas de validación fluctuaron entre épocas; por eso la selección se basó en la menor pérdida de validación y no en la última época ni en la pérdida de entrenamiento.

#### Evaluación final en el test reservado

Ambos checkpoints se evaluaron sobre las mismas 7,536 galaxias. La v2.1 obtuvo mejores resultados globales que el baseline:

| Modelo | Aciertos | Exactitud | Exactitud balanceada | F1 macro |
|---|---:|---:|---:|---:|
| CNN original (baseline) | 5,708 / 7,536 | 0.7574 | 0.7751 | 0.7545 |
| CNN v2.1 | **6,190 / 7,536** | **0.8214** | **0.8294** | **0.8165** |

La v2.1 acertó **482 galaxias más**: 443 aciertos adicionales en la clase `spiral_arms_no` y 39 en `spiral_arms_yes`. Su F1 por clase también aumentó: de 0.7814 a 0.8465 para `spiral_arms_no` y de 0.7276 a 0.7866 para `spiral_arms_yes`. Los errores de la v2.1 fueron 953 galaxias sin brazos predichas como positivas y 393 galaxias con brazos predichas como negativas.

<table>
  <thead>
    <tr>
      <th align="center" width="50%">CNN original (baseline)</th>
      <th align="center" width="50%">CNN v2.1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="data/processed/v2_1/evaluation/test/baseline/confusion_matrix.png" alt="Matriz de confusión del baseline en el test nuevo de part3" width="100%"></td>
      <td align="center"><img src="data/processed/v2_1/evaluation/test/v2_1/confusion_matrix.png" alt="Matriz de confusión de la CNN v2.1 en el test nuevo de part3" width="100%"></td>
    </tr>
  </tbody>
</table>

**Qué mide y qué no mide esta comparación.** Esta tabla compara el **baseline contra la v2.1**, no la v2 contra la v2.1. Por eso la diferencia de 482 aciertos mezcla tres efectos: la arquitectura (cuatro bloques, BatchNorm y capa intermedia), el presupuesto de entrenamiento (ver la tabla de épocas) y el mayor volumen de datos de entrenamiento. No se puede afirmar cuánto de la mejora se debe a los datos adicionales. Los números de la v2 en el holdout anterior de part3 (F1 macro 0.8096) y de la v2.1 en el test nuevo (0.8165) provienen de **muestras distintas** y no deben compararse directamente como efecto de la ampliación.


### `visualize_cnn.py`: visualización de lo que aprende la CNN

<p align="center">
  <img src="data/processed/visualizations/feature_maps_J000005.00-051233.9.png" alt="Historial de entrenamiento de la CNN v2.1" width="100%">
</p>

Un ultimo resultado que podemos obtener, es mediante el codigo ```visualize_cnn.py``` el cual genera imágenes que permiten inspeccionar un checkpoint ya entrenado (baseline, v2 o v2.1). No entrena ni modifica nada: solo lee el checkpoint y un CSV, y guarda PNG en `data/processed/visualizations/`.

**Qué genera**

| Modo (`--mode`) | Archivo de salida | Qué muestra |
|---|---|---|
| `filters` | `first_layer_filters.png` | Los filtros 3×3 RGB de la primera convolución. |
| `feature-maps` | `feature_maps_<iauname>.png` | Para cada galaxia, la entrada y los canales con mayor activación de cada bloque convolucional. |
| `gradcam` | `gradcam.png` | Mapa de calor con las zonas que más influyen en la decisión del modelo. |
| `all` (por defecto) | Los tres anteriores | Filtros, feature maps y Grad-CAM. |


**Parámetros**

| Parámetro | Por defecto | Descripción |
|---|---|---|
| `--model-file` | `data/processed/models/spiral_arms_cnn_v2_1.pt` | Checkpoint a visualizar. |
| `--csv` | `data/processed/v2_1/splits/validation.csv` | CSV del que se eligen las galaxias. Requiere `image_path` y `label`. |
| `--mode` | `all` | `filters`, `feature-maps`, `gradcam` o `all`. |
| `--ids` | sin valor | `iauname` de las galaxias a visualizar. Si se omite, se eligen al azar. |
| `--n-per-class` | `2` | Galaxias por clase cuando no se usa `--ids`. |
| `--errors` | desactivado | Elige galaxias que el modelo clasifica mal, en vez de al azar. |
| `--target` | `pred` | Clase que explica Grad-CAM: la predicha (`pred`) o una forzada (`yes`, `no`). |
| `--channels` | `8` | Canales mostrados por bloque (los de mayor activación media). |
| `--seed` | `42` | Semilla de la selección aleatoria. |
| `--output-dir` | `data/processed/visualizations` | Carpeta de salida. |
| `--device` | `auto` | `auto`, `cpu` o `cuda`. |



## Resumen de resultados

| Evaluación | Muestra | Modelo | Exactitud | Exactitud balanceada | F1 macro |
|---|---|---|---:|---:|---:|
| Validación (partes 1 y 2) | 11,110 | CNN original (v1) | 0.7543 | 0.7667 | 0.7507 |
| Validación (partes 1 y 2) | 11,110 | CNN v2 | 0.8177 | 0.8148 | 0.8102 |
| Holdout de part3 (anterior) | 9,419 | CNN original (v1) | 0.7536 | 0.7720 | 0.7508 |
| Holdout de part3 (anterior) | 9,419 | CNN v2 | 0.8170 | 0.8165 | 0.8096 |
| Test nuevo de part3 | 7,536 | CNN original (v1) | 0.7574 | 0.7751 | 0.7545 |
| Test nuevo de part3 | 7,536 | CNN v2.1 | 0.8214 | 0.8294 | 0.8165 |

Estas cifras se miden **solo sobre galaxias con consenso alto** (≥ 0.7) en la pregunta `has-spiral-arms`; no describen el rendimiento sobre cualquier galaxia del catálogo.

## Limitaciones

- **Alcance de la etiqueta.** La pregunta `has-spiral-arms` solo se muestra a quienes antes indicaron que la galaxia tiene rasgos. La clase 0 significa «no se observaron brazos» entre las galaxias para las que se respondió esa pregunta, no «galaxia no espiral». El modelo no está diseñado para clasificar galaxias lisas o vistas de canto.
- **Composición de la clase 0 (hipótesis sin verificar).** La mediana de votos de la clase 0 es 2. Es posible que esa clase incluya muchas galaxias lisas a las que solo llegaron uno o dos voluntarios, de modo que el modelo aprendería en parte a separar «liso» de «con rasgos» y no solo «con brazos» de «sin brazos». Se puede comprobar uniendo al manifiesto las columnas `smooth-or-featured_*` del catálogo (véase `schema.md`).
- **Ruido de etiquetas.** Con la regla actual (más de 0 votos y consenso ≥ 0.7), una galaxia con uno o dos votos coincidentes recibe etiqueta. Eso limita la exactitud alcanzable, también en validación y test. Todavía no se ha medido el error en función del número de votos o del consenso.
- **Muestra etiquetada sesgada.** Solo se usan galaxias con consenso claro. De las tres partes, 56,363 PNG no tienen fila en el catálogo (causa sin verificar) y 95,201 coincidencias quedan sin etiqueta. Los resultados no se extienden a esas galaxias.
- **Comparaciones confundidas.** La diferencia entre la v1 y la v2 mezcla arquitectura, BatchNorm y presupuesto de épocas (10 frente a 15, con la v1 aún mejorando). La diferencia entre el baseline y la v2.1 mezcla además el volumen de datos (la comparación v2 frente a v2.1 en el test nuevo está pendiente). El experimento de 5 votos cambia a la vez el tamaño, la composición y, probablemente, el balance del entrenamiento.
- **Una sola semilla, sin intervalos de confianza.** Todos los resultados provienen de una corrida con semilla 42. En un test de 7,536 galaxias, el margen de error aproximado de la exactitud es de ±0.9 puntos porcentuales (intervalo binomial del 95%), de modo que diferencias de seis puntos son sólidas, pero diferencias de uno o dos puntos (como la del experimento de tasa de aprendizaje) no lo son. Falta repetir con varias semillas.
- **Selección con pérdida ponderada.** El checkpoint se elige por la pérdida de validación con pesos de clase, que no siempre coincide con el mejor F1 macro.
- **Equilibrio de errores sin ajustar.** En el test nuevo, la v2.1 comete 953 falsos positivos frente a 393 falsos negativos. No se ha ajustado el umbral de decisión, que se podría calibrar en validación.
- **Tests consultados.** Hay tres conjuntos de prueba ya usados: `test.csv` original (baseline), el holdout anterior de part3 (comparación v1 y v2, que luego pasó a entrenamiento o validación de la v2.1) y el test nuevo de part3. No deben usarse para ajustar hiperparámetros.
- **Preprocesamiento simple.** Las imágenes completas se redimensionan a 128 × 128 sin recorte central, sin aumento de datos (rotaciones y volteos) y sin pesos preentrenados.
- **Reproducibilidad.** `data/` no está en el repositorio. Los manifiestos guardan rutas absolutas. Los scripts de entrenamiento sobrescriben el checkpoint si se ejecutan con las rutas por defecto, y `metrics.py` y `final_test.py` solo aceptan checkpoints de 128 px.

## Referencias

- Walmsley, M. et al. (2022). *Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies*. Monthly Notices of the Royal Astronomical Society, 509(3), 3966–3988. [https://doi.org/10.1093/mnras/stab2093](https://doi.org/10.1093/mnras/stab2093).
- Walmsley, M. et al. (2020). *Galaxy Zoo DECaLS data release* [conjunto de datos]. Zenodo. [https://doi.org/10.5281/zenodo.4573248](https://doi.org/10.5281/zenodo.4573248).