# Galaxy Morphology: clasificación de galaxias con aprendizaje profundo

> **Borrador inicial.** Este documento se irá ampliando y corrigiendo a medida que avance el proyecto y se tomen decisiones sobre los datos y los modelos.

## Introducción

Las galaxias tienen distintas formas y estructuras: algunas muestran discos y brazos espirales, mientras que otras se ven lisas o presentan formas más complejas. Clasificar su morfología ayuda a estudiar cómo se forman y evolucionan las galaxias, y cómo se relaciona su estructura con otras propiedades físicas. Hacer esta clasificación a gran escala mediante inspección manual requiere mucho tiempo; por eso resulta útil desarrollar métodos que puedan reconocer patrones en imágenes de forma automática.

## Galaxy Zoo y los datos DECaLS

Galaxy Zoo es un proyecto de ciencia ciudadana en el que voluntarios observan imágenes astronómicas y responden preguntas sobre la morfología de las galaxias. Sus respuestas se agregan como conteos y fracciones de votos. En Galaxy Zoo DECaLS, las preguntas forman un árbol: algunas preguntas posteriores solo se muestran según las respuestas dadas antes. Por ello, una respuesta «no» a una pregunta concreta no siempre significa que la galaxia pertenezca a la categoría opuesta en una clasificación morfológica general.

Este proyecto trabaja inicialmente con el catálogo de voluntarios GZD-5, `gz_decals_volunteers_5.parquet`, y las imágenes PNG de Galaxy Zoo DECaLS. El identificador `iauname` permite enlazar una fila del catálogo con el nombre de su archivo PNG.

### Descarga de los datos

Los archivos se obtienen del registro de [Galaxy Zoo DECaLS en Zenodo](https://doi.org/10.5281/zenodo.4573248), que incluye el catálogo de clasificaciones, el [esquema de las columnas (`schema.md`)](https://zenodo.org/records/4573248/files/schema.md) y las imágenes en cuatro archivos ZIP. Para este primer experimento se descargan:

- `gz_decals_volunteers_5.parquet`, con las clasificaciones de voluntarios de la campaña GZD-5;
- `gz_decals_dr5_png_part1.zip` y `gz_decals_dr5_png_part2.zip`, con la primera y segunda parte de las imágenes PNG.

Se descargan desde la sección **Files** del registro de Zenodo y se extraen dentro de `data/`, conservando los nombres de carpeta `gz_decals_dr5_png_part1` y `gz_decals_dr5_png_part2`. El Parquet se guarda como `data/gz_decals_volunteers_5.parquet`. El catálogo CSV contiene la misma tabla, pero este proyecto usa Parquet para leer solo las columnas necesarias. Las partes 1 y 2 representan aproximadamente la mitad del volumen total de imágenes publicado; las partes 3 y 4 se podrán incorporar más adelante.

La carpeta local `data/` está excluida de Git mediante `.gitignore`, por lo que las imágenes, catálogos y manifiestos no se suben al repositorio. Para reproducir el proyecto, cada persona descarga los archivos desde Zenodo y los coloca en las rutas indicadas arriba.

## Objetivo inicial

El primer objetivo es entrenar un clasificador binario que prediga si en la imagen se observan brazos espirales. Esta tarea se basa en la pregunta `has-spiral-arms` del catálogo. Es un primer acercamiento a la clasificación morfológica y **no equivale todavía a clasificar todas las galaxias como «espirales» o «elípticas»**.

Para reducir la ambigüedad de las etiquetas, se conservan los objetos con consenso alto de voluntarios:

- `has-spiral-arms_yes_fraction >= 0.7`: etiqueta 1, brazos espirales observados.
- `has-spiral-arms_no_fraction >= 0.7`: etiqueta 0, brazos espirales no observados.
- Los casos restantes y los objetos sin votos para esa pregunta se excluyen del primer conjunto etiquetado.

El umbral 0.7 es una decisión inicial del proyecto; se podrá comparar con otros umbrales más adelante. Las preguntas del árbol son condicionales, así que la clase 0 debe entenderse como «no se observaron brazos» entre las galaxias para las que se respondió esa pregunta, no como una etiqueta universal de galaxia no espiral.

## Enfoque con CNN, por etapas

Una red neuronal convolucional (CNN) aprende patrones directamente de las imágenes. En las primeras capas puede responder a contrastes y bordes; en capas posteriores combina esos patrones para reconocer estructuras más amplias. Se entrenará con imágenes como entradas y las etiquetas derivadas de los votos como respuestas objetivo. Las imágenes se procesarán por lotes, no es necesario cargarlas todas en memoria al mismo tiempo.

El problema se abordará gradualmente:

1. Preparar y comprobar el emparejamiento entre PNG y catálogo mediante `iauname`.
2. Entrenar un primer clasificador binario para la presencia visible de brazos espirales.
3. Evaluar el modelo con imágenes etiquetadas reservadas para prueba.
4. Cuando el flujo inicial funcione, estudiar etiquetas alternativas o más clases morfológicas y considerar la estructura jerárquica del árbol.

Para el primer experimento se usarán únicamente `gz_decals_dr5_png_part1` y `gz_decals_dr5_png_part2`. Estas dos partes suman aproximadamente la mitad del volumen publicado de imágenes PNG. Esto permite construir y evaluar un primer prototipo antes de incorporar las partes 3 y 4. Solo podrán usarse para aprendizaje supervisado las imágenes que encuentren una fila correspondiente en el catálogo y tengan una etiqueta de consenso según la regla definida.

## Preparación de datos

El script `filterdata.py` realiza este primer procesamiento:

- lee del Parquet solo el identificador, el total de votos y las fracciones de respuestas «sí» y «no»;
- recorre las carpetas de imágenes de las partes 1 y 2 y las enlaza por `iauname`;
- aplica el umbral de consenso 0.7 y omite casos ambiguos o sin votos;
- guarda un manifiesto con la ruta de imagen, etiqueta y datos de votos, además de listas de identificadores sin correspondencia.

Ejecución desde la carpeta del proyecto:

```bash
python filterdata.py
```

El manifiesto y los reportes se guardan en `data/processed/`. Antes de entrenar se revisarán los conteos de clases y ejemplos de imágenes para comprobar la calidad del emparejamiento y de las etiquetas.

### Partición para entrenamiento, validación y prueba

El script `split_data.py` lee el manifiesto y crea tres particiones con las mismas columnas y rutas de imagen. La división es estratificada por `label`, para conservar proporciones similares de las clases en cada grupo, y usa una semilla fija (`42`) para que el resultado sea reproducible. Las imágenes no se
copian ni se mueven: cada CSV contiene las rutas de las imágenes originales.

- `train.csv` (70%): ejemplos usados para ajustar los pesos de la CNN.
- `validation.csv` (15%): ejemplos para revisar el aprendizaje y elegir ajustes.
- `test.csv` (15%): conjunto reservado para la evaluación final.

Antes de guardar las particiones, el script comprueba que los identificadores no estén duplicados, que las etiquetas sean 0 o 1 y que las rutas de imagen existan. Imprime los conteos por clase y por partición para poder revisar el
resultado.

```bash
python3 split_data.py
```

Los tres CSV se guardan en `data/processed/`. El conjunto de prueba debe
mantenerse apartado durante el entrenamiento y la selección de ajustes.

### Revisión visual de las etiquetas

Antes de entrenar, conviene mirar ejemplos reales de ambas clases. El archivo `test.py` toma cuatro galaxias al azar de cada clase en `validation.csv` con una semilla fija y genera una cuadrícula horizontal de dos filas por cuatro columnas: una fila para cada clase y cuatro galaxias en cada fila. Cada imagen
muestra su identificador, la fracción de consenso y el número de votos para la pregunta sobre brazos espirales.

```bash
python3 test.py
```

<!---

Revisar y corregir este segmento
-->

La figura se guarda en `data/sample_images/validation_sample.png`. La carpeta `data/` permanece ignorada por Git excepto esta imagen pequeña, que se incluye para documentar visualmente el conjunto. La cuadrícula sirve para comprobar las rutas y entender qué aspecto tienen las muestras, no demuestra por sí sola que cada
etiqueta sea correcta. Las etiquetas representan el consenso de voluntarios y
la pregunta de Galaxy Zoo se refiere a brazos espirales observados.

La cuadrícula también hace visible una limitación de la regla actual: algunas
galaxias pueden tener una fracción de consenso alta basada en muy pocos votos.
Un consenso de 1.00 con un solo voto no ofrece la misma evidencia que 1.00 con
muchos votos. En esta primera versión se exige consenso de 0.7 y al menos un
voto, pero todavía no se fija un mínimo mayor de respuestas. Antes de entrenar
conviene comparar los conteos y las etiquetas al imponer un mínimo de votos
para esta pregunta. Esa decisión debe documentarse porque cambia el conjunto
de entrenamiento.

![Muestras de validación de ambas clases](data/sample_images/validation_sample.png)

<!---->

### Primer entrenamiento de la CNN

El script `train_cnn.py` es una CNN de referencia escrita en PyTorch. Que ejecutaremos como:

```bash
python3 train_cnn.py
```

El flujo dentro del script es explícito:

1. Lee `train.csv` y `validation.csv`, comprueba etiquetas y rutas, y no abre `test.csv`.
2. `GalaxyDataset` abre cada PNG cuando se necesita, lo convierte a RGB, lo redimensiona a 128 × 128 y representa los píxeles como números entre 0 y 1. `DataLoader` agrupa esos ejemplos en lotes de 32 para evitar cargar todas las imágenes en memoria.
3. `GalaxyCNN` aplica tres bloques convolucionales. Las convoluciones aprenden patrones locales; ReLU introduce no linealidad; MaxPool reduce el tamaño espacial y la capa final produce un puntaje por clase. El número de salidas se obtiene de las etiquetas, lo que permite ampliar el clasificador a más clases codificadas como enteros consecutivos.
4. `CrossEntropyLoss` compara los puntajes con las etiquetas. Usa pesos de clase calculados solo con entrenamiento para compensar el desbalance actual. Adam ajusta los pesos mediante retropropagación.
5. Al final de cada época calcula métricas de entrenamiento y validación. La pérdida de validación elige qué pesos guardar; si deja de mejorar durante tres épocas, se detiene el entrenamiento.
6. Guarda los mejores pesos en `data/processed/models/spiral_arms_cnn.pt` y las métricas por época en `training_history.csv`. El conjunto de prueba queda reservado para una evaluación posterior.

El primer ajuste usa imágenes de 128 × 128, hasta 10 épocas y semilla 42. Es una configuración inicial para aprender y verificar el flujo, más adelante se compararán tamaños de imagen y ajustes. Este script no aplica aumentos de datos ni usa pesos preentrenados, para que el primer experimento sea más fácil de
interpretar.


### Interpretación del primer entrenamiento

El primer entrenamiento terminó las 10 épocas configuradas en CPU. Se usaron 51,846 galaxias para entrenamiento y 11,110 para validación. El conjunto de entrenamiento está desbalanceado: 31,837 imágenes pertenecen a `spiral_arms_no` y 20,009 a `spiral_arms_yes`. La función de pérdida compensó este desbalance con pesos de clase calculados a partir de entrenamiento.

La exactitud de validación osciló entre 0.678 y 0.769. El mejor F1 macro de validación fue 0.760 en la época 7; el F1 macro de la época 10 fue 0.751. La
pérdida de validación más baja se obtuvo en la época 10 (0.4742), por lo que esos son los pesos guardados en `spiral_arms_cnn.pt`: el criterio de guardado es la pérdida de validación, no el F1 macro. La exactitud de entrenamiento en esa época fue 0.763 y la de validación 0.754. Estas cifras muestran un primer resultado moderado, por sí solas no permiten saber qué clase es más difícil de reconocer. Para eso se revisarán las métricas por clase y la matriz de confusión.


## Evaluación inicial en el conjunto de prueba y gráficas

El script `metrics.py` cargó el checkpoint de menor pérdida de validación y
generó predicciones para `test.csv`. Calculó exactitud, exactitud balanceada,
F1 macro y métricas por clase; también guardó la matriz de confusión y las
gráficas del entrenamiento.

Ejecuta desde la carpeta raíz del proyecto:

```bash
python3 metrics.py
```

### Resultados de la evaluación inicial

En el conjunto de prueba, el modelo clasificó correctamente 8,466 de 11,110
galaxias, con una exactitud aproximada de 76.2 %. Reconoció el 71.7 % de las
galaxias `spiral_arms_no` y el 83.3 % de las `spiral_arms_yes`; los errores más
frecuentes fueron galaxias sin brazos espirales predichas como positivas.

La pérdida de entrenamiento y validación descendió durante las 10 épocas. La
exactitud y el F1 macro de ambas particiones terminaron alrededor de 0.75 y se
mantuvieron próximos, sin una separación creciente visible.

![Matriz de confusión del conjunto de prueba](data/processed/models/confusion_matrix_test.png)

![Historial de entrenamiento y validación](data/processed/models/training_history.png)

El conjunto de prueba ya se consultó para esta evaluación inicial. Los
experimentos nuevos se compararán con validación; para medir imparcialmente el
modelo elegido después de esos ajustes, se deberá reservar un test nuevo que
no intervenga en la selección.

## Comparación automatizada de experimentos

El archivo `run_experiments.py` organiza cuatro corridas controladas, cambiando
una variable respecto a la línea base existente:

| Experimento | Cambio | Estado |
|---|---|---|
| `learning_rate_0p0003` | Tasa de aprendizaje 0.0003, frente a 0.001 | Completado: 10 épocas |
| `weight_decay_0p0001` | Regularización L2 `weight_decay=0.0001` | Interrumpido por el límite: 7 épocas |
| `minimum_votes_5` | Al menos 5 votos en entrenamiento; consenso ≥0.7 | No iniciado: se agotó el tiempo |
| `image_size_224` | Resolución de 224 × 224, frente a 128 × 128 | No iniciado: se agotó el tiempo |

La CNN y sus demás parámetros se mantienen iguales. `weight_decay` modifica la
optimización, no la arquitectura de la red. La corrida de referencia reutiliza
el checkpoint y el historial ya generados; no vuelve a consumir tiempo de
entrenamiento. Para el experimento de votos solo se filtran los ejemplos de
entrenamiento; todas las corridas usan la misma partición de validación para
que sus métricas sean comparables. El pipeline no abre `test.csv`.

Desde la carpeta raíz del proyecto, inicia la serie con un límite total de ocho
horas:

```bash
python3 run_experiments.py
```

El pipeline detiene una corrida si se alcanza el límite y conserva el historial
de las épocas completadas. Para cambiar el límite, por ejemplo a diez horas:

```bash
python3 run_experiments.py --max-hours 10
```

Cada ejecución crea una carpeta identificada por fecha y hora bajo
`data/processed/experiments/`. Allí guarda `experiments_summary.csv`, la
configuración de cada corrida, copias de `train.csv` y `validation.csv`, el
mejor modelo, el historial, una gráfica de entrenamiento y el registro de
salida en `logs/train.log`. El resumen compara la época con menor pérdida de
validación y reporta exactitud, exactitud balanceada y F1 macro. La validación
se usa para comparar experimentos; el conjunto de prueba no participa en esta
búsqueda.

### Resultados de la corrida del 30 de noviembre de 2026

La tabla compara la línea base con las corridas que sí comenzaron. Las métricas
corresponden a la época con menor pérdida de validación, el criterio que usa el
entrenador para guardar los pesos. La corrida de `weight_decay` es parcial y sus
métricas son provisionales.

| Modelo | Épocas | Mejor época | Pérdida val. | Exactitud val. | Exactitud balanceada | F1 macro val. |
|---|---:|---:|---:|---:|---:|---:|
| Línea base: 128 px, LR 0.001, sin `weight_decay` | 10/10 | 10 | 0.4742 | **0.7543** | **0.7667** | **0.7507** |
| LR 0.0003 | 10/10 | 8 | 0.5037 | 0.7371 | 0.7568 | 0.7351 |
| `weight_decay=0.0001` | 7/10 | 6 | 0.5094 | 0.7240 | 0.7499 | 0.7231 |

En esta comparación, la línea base obtuvo las mejores métricas de validación.
La tasa de aprendizaje 0.0003 no mejoró el resultado. `weight_decay` también
iba por debajo en su mejor checkpoint guardado, pero la ejecución terminó antes
de completar las épocas; no se considera una comparación definitiva. Los
experimentos de 5 votos y 224 px todavía no tienen resultados.

Las curvas muestran la evolución de cada corrida. La curva de `weight_decay`
solo incluye las épocas que alcanzó antes del límite de ocho horas.

![Historial de entrenamiento de la línea base](data/processed/models/training_history.png)

![Historial del experimento con tasa de aprendizaje 0.0003](data/processed/experiments/20261130_014352/learning_rate_0p0003/training_history.png)

![Historial parcial del experimento con weight decay](data/processed/experiments/20261130_014352/weight_decay_0p0001/training_history.png)

El resumen reproducible está en
`data/processed/experiments/20261130_014352/experiments_summary.csv`; las
configuraciones e historiales de cada corrida están junto a sus gráficas.

## Estado del proyecto

- [x] Descargar y explorar el catálogo de voluntarios GZD-5.
- [x] Preparar un script inicial para enlazar imágenes y etiquetas.
- [ ] Revisar el manifiesto y el balance entre clases.
- [x] Escribir el script para crear particiones reproducibles 70/15/15.
- [ ] Generar y revisar las particiones de entrenamiento, validación y prueba.
- [x] Crear una cuadrícula visual de ejemplos de validación por clase.
- [x] Escribir el script de entrenamiento de la CNN de referencia.
- [x] Entrenar la CNN de referencia y guardar los mejores pesos según validación.
- [x] Evaluar la CNN de referencia con el conjunto de prueba y revisar las gráficas.
- [x] Comparar parcialmente tasa de aprendizaje y weight decay; quedan pendientes votos y resolución.
- [ ] Comparar resultados y ampliar gradualmente el problema.

## Referencias

- Walmsley, M. et al. (2022). *Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies*. Monthly Notices of the Royal Astronomical Society, 509(3), 3966–3988. [https://doi.org/10.1093/mnras/stab2093](https://doi.org/10.1093/mnras/stab2093).
- Walmsley, M. et al. (2020). *Galaxy Zoo DECaLS data release* [conjunto de datos]. Zenodo. [https://doi.org/10.5281/zenodo.4573248](https://doi.org/10.5281/zenodo.4573248).
