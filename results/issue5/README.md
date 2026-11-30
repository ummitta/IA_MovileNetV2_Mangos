# Evaluación de los tres modelos en MangoLeafBD

Se reutilizaron los checkpoints de `runs/issue3-completa-pc` y `runs/issue4-completa-pc`,
entrenados en CUDA con semilla 42. Las dos configuraciones de MobileNetV2 solo difieren en la
probabilidad de Dropout. Las tres corridas completaron 10 épocas con la base congelada y 20 de
ajuste fino. En las tres, la pérdida de validación mínima se obtuvo en la época global 30.
La evaluación se ejecutó en CPU con cuatro hilos y usó las mismas 150 imágenes de prueba,
en modo evaluación y con el preprocesamiento compartido sin aumentos aleatorios.

| Corrida | Pérdida mínima de validación | Aciertos | Exactitud global | Exactitud macro uno contra el resto | Sensibilidad macro | Especificidad macro | Precisión macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 con Dropout 0,5 | 0,043225 | 149/150 | 99,33 % | 99,83 % | 99,34 % | 99,90 % | 99,38 % |
| MobileNetV2 sin Dropout | 0,030595 | 149/150 | 99,33 % | 99,83 % | 99,34 % | 99,90 % | 99,38 % |
| ResNet-18 | 0,034004 | 149/150 | 99,33 % | 99,83 % | 99,34 % | 99,90 % | 99,38 % |

![Curvas de pérdida de entrenamiento y validación con el inicio del ajuste fino y la época seleccionada](loss_curves.svg)

## Efecto de retirar Dropout

La pérdida de validación sin Dropout fue de 0,626224 frente a 0,742904 al terminar la fase
congelada (época 10), de 0,086386 frente a 0,126691 a mitad del ajuste fino (época 20) y de
0,030595 frente a 0,043225 en la época seleccionada (30). La disminución final fue de 0,012630
unidades de entropía cruzada. En prueba, las dos variantes produjeron las mismas 150 predicciones.
La diferencia fue de **0,00 puntos porcentuales** en exactitud global y en todas las métricas
por clase y macro.

![Matrices de confusión 8 × 8 con filas reales y columnas predichas](confusion_matrices.svg)

Ambas variantes de MobileNetV2 clasificaron una de las 19 imágenes de *Sooty Mould* como
*Gall Midge*. ResNet-18 clasificó esa misma imagen como *Powdery Mildew*. Frente a MobileNetV2
con Dropout 0,5, ResNet-18 redujo la pérdida mínima de validación en 0,009221. En prueba, la
exactitud global y las métricas macro se mantuvieron. La precisión de *Gall Midge* pasó
de 95 % a 100 % (+5,00 pp) y la de *Powdery Mildew* pasó de 100 % a 95 % (−5,00 pp). La
sensibilidad de *Sooty Mould* fue de 18/19 (94,74 %) en los tres modelos.

El empate de MobileNetV2 corresponde a una semilla y una partición. Sobre 150 imágenes,
un acierto equivale a 0,67 puntos porcentuales de exactitud global. Harían falta más semillas
para estimar cuánto varía el efecto de retirar Dropout.

## Independencia entre entrenamiento y prueba

Las 1.000 imágenes originales del ZIP de MangoLeafBD coinciden con los SHA-256 del
manifiesto. Las rutas, los hashes exactos y los grupos de duplicados detectados por el
manifiesto son disjuntos entre particiones. La agrupación perceptual original exige
distancia dHash cero después de rotaciones en múltiplos de 90°.

Una revisión posterior encontró **al menos nueve imágenes de prueba** con tomas de la
misma hoja en entrenamiento. Los tres modelos acertaron esas nueve etiquetas. Por ejemplo,
las fotografías de *Sooty Mould* `IMG_20211108_123545 (Custom).jpg` (entrenamiento) e
`IMG_20211108_123548 (Custom).jpg` (prueba) muestran el mismo patrón de manchas y borde
de hoja, con distinto encuadre. El [registro de la revisión](visual_overlap.csv) recoge
diez pares con nueve imágenes de prueba únicas.

Se evaluaron candidatos de la misma clase con dHash rotacional a distancia de hasta 10
bits o marcas de captura separadas por hasta 12 segundos. Se cotejaron rasgos locales
SIFT, se alinearon las tomas con una transformación afín estimada mediante RANSAC y
se revisaron visualmente los pares registrados. La correlación del CSV se calcula sobre
la zona superpuesta tras la alineación. El examen fue parcial y pueden existir más pares.

El 99,33 % es la exactitud observada en el reparto usado. Para medir la generalización
a hojas independientes, primero hay que agrupar sus tomas antes de dividir los datos y
luego volver a entrenar y evaluar ambos modelos.

## Métricas y archivos

Para cada clase, VP es la diagonal de la matriz, FN es el resto de la fila, FP es el resto de
la columna y VN son los ejemplos restantes. El soporte es VP + FN. Los CSV expresan las
métricas como proporciones y las diferencias como puntos porcentuales.

| Métrica | Cálculo |
| --- | --- |
| Exactitud global multiclase | Suma de la diagonal / N |
| Exactitud uno contra el resto | (VP + VN) / N |
| Sensibilidad | VP / (VP + FN) |
| Especificidad | VN / (VN + FP) |
| Precisión | VP / (VP + FP) |

Cada promedio macro es la media aritmética de las ocho clases. Si un denominador vale cero,
se usa 0 para la métrica de esa clase y se incluye en el promedio. En estas corridas todos los
denominadores fueron positivos.

- [450 predicciones por imagen](predictions.csv).
- Matrices CSV de [MobileNetV2 con Dropout](confusion_dropout_0.5.csv),
  [MobileNetV2 sin Dropout](confusion_dropout_0.0.csv) y [ResNet-18](confusion_resnet18.csv).
- [Métricas por clase](class_metrics.csv), [exactitud global y promedios macro](summary.csv)
  y [diferencias frente a MobileNetV2 con Dropout 0,5](deltas_pp.csv).
- [Hashes de los checkpoints, configuraciones, historiales y manifiesto, y versiones de ejecución](evaluation.json).

## Reproducción

El verificador del manifiesto recalculó los hashes y abrió las 1.000 imágenes seleccionadas.
Cada matriz sumó 150 y cada fila coincidió con el soporte de su clase en el manifiesto.
La exactitud recalculada desde las predicciones fue igual a la suma de la diagonal dividida por
150. Dos ejecuciones independientes en el mismo entorno produjeron diez archivos idénticos
byte a byte, incluidos los CSV, el JSON y las figuras SVG.

Después de ejecutar el comando de [evaluación del README principal](../../README.md#evaluar-los-tres-checkpoints-issue-5),
compara la salida con los resultados guardados desde la raíz del repositorio.

```bash
diff -ru --exclude=README.md results/issue5 runs/issue5-replica
```
