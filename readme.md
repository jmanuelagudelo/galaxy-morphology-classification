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

## Estado del proyecto

- [x] Descargar y explorar el catálogo de voluntarios GZD-5.
- [x] Preparar un script inicial para enlazar imágenes y etiquetas.
- [ ] Revisar el manifiesto y el balance entre clases.
- [ ] Crear particiones de entrenamiento, validación y prueba.
- [ ] Entrenar y evaluar una CNN de referencia.
- [ ] Comparar resultados y ampliar gradualmente el problema.

## Referencias

- Walmsley, M. et al. (2022). *Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies*. Monthly Notices of the Royal Astronomical Society, 509(3), 3966–3988. [https://doi.org/10.1093/mnras/stab2093](https://doi.org/10.1093/mnras/stab2093).
- Walmsley, M. et al. (2020). *Galaxy Zoo DECaLS data release* [conjunto de datos]. Zenodo. [https://doi.org/10.5281/zenodo.4573248](https://doi.org/10.5281/zenodo.4573248).
