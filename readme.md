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

Antes de entrenar, conviene mirar ejemplos reales de ambas clases. El archivo
`tmp.py` toma cuatro galaxias al azar de cada clase en `validation.csv` con una
semilla fija y genera una cuadrícula horizontal de dos filas por cuatro
columnas. Cada imagen muestra su identificador y la fracción de consenso.
Además, el script imprime el cruce del catálogo Parquet con las imágenes de las
partes 1, 2 y 3, y compara los conteos, las clases y los votos disponibles.

```bash
python3 tmp.py
```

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

El primer ajuste usa imágenes de 128 × 128, hasta 10 épocas y semilla 42. Es una configuración inicial para aprender y verificar el flujo. Este script no aplica aumentos de datos ni usa pesos preentrenados, para que el primer experimento sea más fácil de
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

## Comparación de experimentos

Se compararon dos cambios con la línea base: reducir la tasa de aprendizaje de
0.001 a 0.0003 y exigir al menos cinco votos para los ejemplos de entrenamiento.
Se mantuvieron la arquitectura, el tamaño de imagen (128 × 128), la semilla y
la partición de validación. En el segundo experimento el filtro redujo el
entrenamiento de 51,846 a 16,887 galaxias; la validación permaneció en 11,110.
Ninguna de estas corridas utilizó `test.csv`.

La tabla reporta las métricas de la época con menor pérdida de validación, que
es el criterio usado para guardar el checkpoint.

| Modelo | Épocas completadas | Mejor época | Pérdida val. | Exactitud val. | Exactitud balanceada | F1 macro val. |
|---|---:|---:|---:|---:|---:|---:|
| Línea base: LR 0.001, mínimo 1 voto | 10/10 | 10 | **0.4742** | **0.7543** | **0.7667** | **0.7507** |
| LR 0.0003 | 10/10 | 8 | 0.5037 | 0.7371 | 0.7568 | 0.7351 |
| Mínimo 5 votos | 4/10* | 1 | 0.5793 | 0.6848 | 0.7116 | 0.6842 |

\* El experimento de cinco votos terminó mediante parada temprana después de
cuatro épocas; se guardaron los pesos de la primera, que tuvo la menor pérdida
de validación.

### Interpretación y conclusión

La línea base obtuvo el mejor resultado de validación. Reducir la tasa de
aprendizaje disminuyó el F1 macro en 0.0155 puntos (de 0.7507 a 0.7351), así
que este cambio no mejoró la clasificación con la configuración probada.
Exigir cinco votos produjo una caída mayor: el F1 macro bajó 0.0665 puntos,
hasta 0.6842, y la exactitud balanceada pasó de 0.7667 a 0.7116. Con estos
datos, el filtro de cinco votos no compensó la reducción del conjunto de
entrenamiento.

El resultado de cinco votos también fue menos estable entre épocas: la mejor
pérdida de validación apareció en la primera época, aumentó con fuerza en las
dos siguientes y volvió a acercarse al mejor valor en la cuarta. Esto sugiere
que, con la receta actual, el modelo no generalizó bien desde el subconjunto
reducido a la validación completa. No demuestra que los votos adicionales sean
perjudiciales en general: para probar esa hipótesis haría falta ajustar de
forma controlada el entrenamiento y evaluar el filtro también sobre un
conjunto de validación definido de manera coherente.

Entre esos tres experimentos, la línea base sigue siendo la opción más sólida.
La corrida de 5 votos sirve como comparación exploratoria, no como reemplazo de
la línea base. Estas métricas son de validación y no reemplazan una evaluación
final independiente; la prueba original ya se usó para evaluar la línea base.

![Historial de entrenamiento de la línea base](data/processed/models/training_history.png)

![Historial del experimento con tasa de aprendizaje 0.0003](data/processed/experiments/20261130_014352/learning_rate_0p0003/training_history.png)

![Historial del experimento con mínimo de cinco votos](data/processed/experiments/20261130_112631/minimum_votes_5/training_history.png)

Los resúmenes, configuraciones e historiales están en
`data/processed/experiments/20261130_014352/` y
`data/processed/experiments/20261130_112631/`.

## Segunda versión: CNN con cuatro bloques convolucionales

El archivo `train_cnn_v2.py` se creó como una copia independiente de
`train_cnn.py`. Conserva el conjunto de datos, el preprocesamiento de imágenes
a 128 × 128 RGB, los lotes de 32, la pérdida con pesos de clase, Adam, la tasa
de aprendizaje 0.001, la semilla 42 y la parada temprana basada en la pérdida
de validación. Los resultados se guardan por separado en
`spiral_arms_cnn_v2.pt` y `training_history_v2.csv`; el checkpoint identifica
la arquitectura como `cnn_4blocks_bn_v2`.

El cambio principal fue aumentar la capacidad de la red para aprender patrones
visuales en varias escalas. La CNN original tiene tres bloques convolucionales
con 16, 32 y 64 canales. La v2 usa cuatro bloques con 16, 32, 64 y 128 canales;
cada bloque aplica convolución 3 × 3, BatchNorm, ReLU y MaxPool. Después usa
agrupación adaptativa y una cabeza clasificadora con una capa intermedia de 64
unidades y dropout de 0.3, antes de producir los puntajes de las dos clases.
Esta arquitectura tiene 106,066 parámetros entrenables para la clasificación
binaria. El objetivo fue comprobar si una red con mayor capacidad y una cabeza
intermedia podía mejorar la detección de estructuras espirales. Como se
cambiaron varios componentes de la arquitectura a la vez, esta comparación
mide el efecto del conjunto de cambios y no permite atribuir la mejora a un
componente individual.

La v2 se configuró para un máximo de 15 épocas y mantuvo la paciencia en 3. La
corrida terminó tras completar 9 épocas por parada temprana. El checkpoint
seleccionado fue el de la época 6, que tuvo la menor pérdida de validación
(0.4011); las épocas 7, 8 y 9 no la mejoraron. El entrenamiento no usó
`test.csv`.

## Comparación de la CNN v2 con la línea base

`metrics.py` puede cargar los dos checkpoints y sus historiales, reconocer la
arquitectura guardada en cada checkpoint y producir matrices de confusión,
reportes por clase y curvas de entrenamiento en carpetas separadas. La
comparación se hizo sobre las mismas 11,110 filas de `validation.csv` para
ambos modelos:

```bash
python3 metrics.py --compare --split validation
```

| Modelo | Exactitud | Exactitud balanceada | F1 macro |
|---|---:|---:|---:|
| CNN original: tres bloques | 0.7543 | 0.7667 | 0.7507 |
| CNN v2: cuatro bloques y cabeza intermedia | **0.8177** | **0.8148** | **0.8102** |

En esta validación, la v2 aumentó el F1 macro en 0.0596 (5.96 puntos
porcentuales) y la exactitud en 0.0635 (6.35 puntos porcentuales). El F1 por
clase también subió: de 0.7807 a 0.8480 para `spiral_arms_no` y de 0.7206 a
0.7725 para `spiral_arms_yes`. El recall de `spiral_arms_yes` bajó levemente,
de 0.8211 a 0.8018, mientras su precisión aumentó de 0.6420 a 0.7453.

Los resultados favorecen a la v2 como candidata según validación. No son una
evaluación final independiente: el `test.csv` actual ya se usó para evaluar la
CNN original y no se empleó para esta comparación. Para informar el desempeño
final de la v2 se debe reservar un conjunto de prueba nuevo, no usado para
entrenar ni seleccionar modelos.

### Matrices de confusión en validación

![Matriz de confusión de la CNN original en validación](data/processed/models/model_comparison_validation/validation/baseline/confusion_matrix.png)

![Matriz de confusión de la CNN v2 en validación](data/processed/models/model_comparison_validation/validation/v2/confusion_matrix.png)

### Historiales de entrenamiento

![Historial de entrenamiento de la CNN original](data/processed/models/model_comparison_validation/validation/baseline/training_history.png)

![Historial de entrenamiento de la CNN v2](data/processed/models/model_comparison_validation/validation/v2/training_history.png)

El resumen numérico, los reportes por clase y las predicciones están en
`data/processed/models/model_comparison_validation/validation/`.

## Comparación de v1 y v2 con datos reservados de la parte 3

Para comparar los checkpoints existentes fuera de los datos de partes 1 y 2,
`final_test.py` reservó de forma estratificada 9,419 galaxias etiquetadas de la
parte 3: 5,829 `spiral_arms_no` y 3,590 `spiral_arms_yes`. Ambos modelos se
evaluaron sobre exactamente las mismas imágenes.

| Modelo | Exactitud | Exactitud balanceada | F1 macro | F1 `spiral_arms_no` | F1 `spiral_arms_yes` |
|---|---:|---:|---:|---:|---:|
| CNN original (v1) | 0.7536 | 0.7720 | 0.7508 | 0.7772 | 0.7244 |
| CNN de cuatro bloques (v2) | **0.8170** | **0.8165** | **0.8096** | **0.8470** | **0.7723** |

Los aciertos, desglosados por etiqueta real, muestran dónde se produce la
diferencia:

| Etiqueta real | CNN v1: aciertos | CNN v2: aciertos | Diferencia v2 − v1 |
|---|---:|---:|---:|
| `spiral_arms_no` | 4,048 / 5,829 (69.45%) | **4,771 / 5,829 (81.85%)** | **+723** |
| `spiral_arms_yes` | **3,050 / 3,590 (84.96%)** | 2,924 / 3,590 (81.45%) | −126 |
| **Total** | 7,098 / 9,419 (75.36%) | **7,695 / 9,419 (81.70%)** | **+597** |

La v2 acierta 597 galaxias más en total, aunque la v1 acierta 126 más de las
que sí tienen brazos espirales. La ventaja global de v2 se debe a que acierta
723 galaxias más de la clase `spiral_arms_no`; por eso, la elección favorece a
v2 según exactitud balanceada y F1 macro, pero depende del costo que se asigne
a cada tipo de error.

En esta comparación, la v2 mejora el F1 macro en 5.89 puntos porcentuales y
la exactitud en 6.34 puntos. También aumenta el F1 de ambas clases. Para
`spiral_arms_yes`, el recall baja de 0.8496 a 0.8145, mientras la precisión
sube de 0.6313 a 0.7343; para `spiral_arms_no`, el recall mejora de 0.6945 a
0.8185. En conjunto, la v2 ofrece el mejor equilibrio entre las clases según
F1 macro y exactitud balanceada.

### Matrices de confusión en el segmento reservado de part3

![Matriz de confusión de la CNN original en el test de part3](data/processed/final_test_part3/baseline_v1/confusion_matrix.png)

![Matriz de confusión de la CNN v2 en el test de part3](data/processed/final_test_part3/cnn_v2/confusion_matrix.png)

Los reportes por clase, las predicciones y el resumen están en
`data/processed/final_test_part3/`. El archivo `part3_holdout.csv` identifica
las galaxias reservadas y debe quedar fuera de cualquier reentrenamiento.

## Selección de la v2 y ampliación de datos

La CNN v2 se elige para la siguiente etapa porque superó a la original tanto
en validación como en el segmento reservado de la parte 3. En validación, el
F1 macro fue 0.8102 frente a 0.7507; en part3 fue 0.8096 frente a 0.7508.
La comparación de part3 corresponde a los checkpoints actuales y no mide aún
el rendimiento de la v2 reentrenada con el pool ampliado.

El cruce de las imágenes de las tres partes con el catálogo Parquet encontró
272,725 identificadores PNG únicos. De ellos, 216,362 coinciden con el
catálogo; 56,363 no tienen registro y 95,201 coincidencias no tienen una
etiqueta que cumpla el criterio del proyecto (más de 0 votos y consenso
≥ 0.7). El pool supervisado resultante contiene 121,161 galaxias etiquetadas.

| Conjunto | `spiral_arms_no` | `spiral_arms_yes` | Total | Proporción no / sí |
|---|---:|---:|---:|---:|
| `train.csv` histórico (partes 1 y 2) | 31,837 | 20,009 | 51,846 | 61.41% / 38.59% |
| Pool etiquetado completo (partes 1 y 2) | 45,482 | 28,584 | 74,066 | 61.41% / 38.59% |
| Aporte etiquetado de la parte 3 | 29,143 | 17,952 | 47,095 | 61.88% / 38.12% |
| Pool etiquetado completo (partes 1, 2 y 3) | 74,625 | 46,536 | 121,161 | 61.59% / 38.41% |

La parte 3 aporta 47,095 ejemplos etiquetados: el pool completo crece un
63.6% frente a las partes 1 y 2. Ambas clases aumentan en proporciones
similares (+64.08% para `spiral_arms_no` y +62.80% para `spiral_arms_yes`),
por lo que el balance de clases cambia poco: la proporción de `spiral_arms_no`
sube 0.18 puntos porcentuales. El aumento ofrece más ejemplos para entrenar
la v2 sin alterar sustancialmente la composición de clases.

En el pool combinado, el promedio de votos por galaxia es algo menor que en el
pool anterior: pasa de 3.617 a 3.379 para `spiral_arms_no` y de 12.641 a
11.855 para `spiral_arms_yes`. La mediana se mantiene en 2 y 4 votos,
respectivamente, y el consenso medio permanece cercano (0.973→0.975 y
0.949→0.950). Por tanto, la nueva muestra conserva un nivel de consenso
similar bajo el filtro aplicado, aunque incorpora ejemplos con menos votos en
promedio.

### Reentrenamiento de la CNN v2.1 con las tres partes

La CNN v2.1 conserva la arquitectura de cuatro bloques de la v2 y se entrenó
con las galaxias etiquetadas de part1, part2 y part3. Las 9,419 galaxias del
holdout anterior se incorporaron a train o validation. Para la evaluación
final se reservó un segmento nuevo y estratificado de part3, excluyendo esos
identificadores ya evaluados. Ese test no intervino en el entrenamiento ni en
la selección del checkpoint. La validación corresponde al 15% del manifiesto y
el test al 20% del pool elegible de part3 restante.

Los scripts rechazan escribir sobre archivos existentes. El manifiesto y las
particiones se guardan bajo `data/processed/v2_1/`, sin cambiar los CSV de la
línea base:

```bash
python3 filterdata.py \
  --parts 1 2 3 \
  --output-file data/processed/v2_1/gzd5_part1_part2_part3_labeled_manifest.csv

python3 split_data.py \
  --manifest-file data/processed/v2_1/gzd5_part1_part2_part3_labeled_manifest.csv \
  --output-dir data/processed/v2_1/splits \
  --test-source-part 3 \
  --previous-part3-holdout data/processed/final_test_part3/part3_holdout.csv \
  --test-fraction 0.20 \
  --validation-fraction 0.15
```

El checkpoint y el historial también tendrán nombres propios. `train_cnn_v2.py`
usa las rutas indicadas por los argumentos y no abre el archivo de test:

```bash
python3 train_cnn_v2.py \
  --train-file data/processed/v2_1/splits/train.csv \
  --validation-file data/processed/v2_1/splits/validation.csv \
  --model-file data/processed/models/spiral_arms_cnn_v2_1.pt \
  --history-file data/processed/models/training_history_v2_1.csv
```

El test quedó en `data/processed/v2_1/splits/test.csv`. Para comparar el
baseline y v2.1 sobre las mismas imágenes y guardar las métricas, matrices,
predicciones e historiales, se usó:

```bash
python3 metrics.py \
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

El manifiesto combinó 121,161 galaxias: 74,625 `spiral_arms_no` y 46,536
`spiral_arms_yes`. La partición estratificada reservó 95,450 para
entrenamiento, 18,175 para validación y 7,536 para el test final. Este último
contiene solo imágenes de part3 y no se cruza con el holdout anterior.

| Partición | `spiral_arms_no` | `spiral_arms_yes` | Total |
|---|---:|---:|---:|
| Entrenamiento | 58,771 | 36,679 | 95,450 |
| Validación | 11,191 | 6,984 | 18,175 |
| Test nuevo de part3 | 4,663 | 2,873 | 7,536 |

Se entrenó en CPU con imágenes RGB de 128 × 128, lotes de 32, tasa de
aprendizaje 0.001, weight decay 0, semilla 42 y un máximo de 15 épocas. La
parada temprana mantuvo paciencia 3 y vigiló la pérdida de validación. La
pérdida más baja apareció en la época 5 (0.3829); tras tres épocas sin mejorar,
el entrenamiento terminó en la época 8. Se conservaron los pesos de la época
5, con exactitud de validación 0.8204 y F1 macro 0.8151. La parada temprana no
descartó esos pesos: el checkpoint guardado corresponde a la mejor pérdida de
validación.

![Historial de entrenamiento de la CNN v2.1](data/processed/v2_1/evaluation/test/v2_1/training_history.png)

Las curvas muestran que la pérdida de entrenamiento disminuyó de forma
constante. La pérdida y las métricas de validación fluctuaron entre épocas;
por eso la selección se basó en la menor pérdida de validación y no en la
última época ni en la pérdida de entrenamiento.

#### Evaluación final en el test reservado

Ambos checkpoints se evaluaron sobre las mismas 7,536 galaxias. La v2.1
obtuvo mejores resultados globales que el baseline:

| Modelo | Aciertos | Exactitud | Exactitud balanceada | F1 macro |
|---|---:|---:|---:|---:|
| CNN original (baseline) | 5,708 / 7,536 | 0.7574 | 0.7751 | 0.7545 |
| CNN v2.1 | **6,190 / 7,536** | **0.8214** | **0.8294** | **0.8165** |

La v2.1 acertó **482 galaxias más**: 443 aciertos adicionales en la clase
`spiral_arms_no` y 39 en `spiral_arms_yes`. Su F1 por clase también aumentó:
de 0.7814 a 0.8465 para `spiral_arms_no` y de 0.7276 a 0.7866 para
`spiral_arms_yes`. Los errores de la v2.1 fueron 953 galaxias sin brazos
predichas como positivas y 393 galaxias con brazos predichas como negativas.

![Matriz de confusión del baseline en el test nuevo de part3](data/processed/v2_1/evaluation/test/baseline/confusion_matrix.png)

![Matriz de confusión de la CNN v2.1 en el test nuevo de part3](data/processed/v2_1/evaluation/test/v2_1/confusion_matrix.png)

En este test, la v2.1 es el mejor de los dos checkpoints según exactitud,
exactitud balanceada y F1 macro. La comparación muestra un mejor desempeño
con el conjunto ampliado, aunque no permite separar cuánto de la mejora se
debe al mayor volumen de datos y cuánto a otras diferencias entre los
entrenamientos. El test ya fue consultado: sus métricas sirven para informar
esta evaluación y no deben usarse para ajustar hiperparámetros ni seleccionar
una nueva variante.

Los resúmenes, reportes por clase, predicciones y gráficas se guardaron en
`data/processed/v2_1/evaluation/test/`. Los archivos `train.csv`,
`validation.csv` y `test.csv` permanecen en `data/processed/v2_1/splits/`.

## Referencias

- Walmsley, M. et al. (2022). *Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies*. Monthly Notices of the Royal Astronomical Society, 509(3), 3966–3988. [https://doi.org/10.1093/mnras/stab2093](https://doi.org/10.1093/mnras/stab2093).
- Walmsley, M. et al. (2020). *Galaxy Zoo DECaLS data release* [conjunto de datos]. Zenodo. [https://doi.org/10.5281/zenodo.4573248](https://doi.org/10.5281/zenodo.4573248).
