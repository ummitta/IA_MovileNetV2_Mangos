# Evaluación de clasificación en MangoLeafBD

Se evaluaron los tres checkpoints originales de las issues #3 y #4, entrenados con semilla 42.
Los modelos recibieron las mismas 150 imágenes de prueba y produjeron 149 aciertos cada uno.
El ajuste fino comienza en la época global 11. Las tres corridas completaron 30 épocas y
seleccionaron la época 30 por su pérdida de validación mínima.

| Corrida | Pérdida de validación mínima | Exactitud global | Exactitud macro uno contra el resto | Sensibilidad macro | Especificidad macro | Precisión macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Dropout 0,5) | 0,044105 | 99,33 % | 99,83 % | 99,34 % | 99,90 % | 99,38 % |
| MobileNetV2 (Dropout 0) | 0,030584 | 99,33 % | 99,83 % | 99,34 % | 99,90 % | 99,38 % |
| ResNet-18 | 0,033998 | 99,33 % | 99,83 % | 99,34 % | 99,90 % | 99,38 % |

![Curvas de pérdida de entrenamiento y validación](loss_curves.svg)

La curva de validación de MobileNetV2 sin Dropout quedó por debajo de la variante con Dropout
0,5 al cerrar la fase congelada (0,626181 frente a 0,740702), a mitad del ajuste fino
(0,086346 frente a 0,127259) y en la época seleccionada (0,030584 frente a 0,044105).
La diferencia final fue de −0,013521 unidades de entropía cruzada. Las dos variantes
emitieron las mismas 150 predicciones de prueba. La diferencia fue de **0,00 puntos
porcentuales** en exactitud global, en los cuatro promedios macro y en cada métrica por clase.

![Matrices de confusión con filas reales y columnas predichas](confusion_matrices.svg)

- **MobileNetV2 con y sin Dropout.** La única confusión de cada corrida fue una imagen de
  *Sooty Mould* predicha como *Gall Midge*. Acertaron 18 de las 19 imágenes de *Sooty Mould*.
  De las 20 predicciones de *Gall Midge*, 19 fueron correctas.
- **ResNet-18 frente a MobileNetV2 con Dropout 0,5.** La pérdida mínima de validación fue
  0,010107 menor y la exactitud global y las métricas macro difirieron en 0,00 puntos
  porcentuales. ResNet-18 clasificó esa misma imagen de *Sooty Mould* como *Powdery Mildew*.
  La precisión de *Gall Midge* subió de 95 % a 100 % (+5,00 pp) y la de *Powdery Mildew*
  bajó de 100 % a 95 % (−5,00 pp). La sensibilidad de *Sooty Mould* fue de 18/19 (94,74 %)
  en las tres corridas.

La comparación de Dropout se limita a una semilla y una partición. Con 150 imágenes, un
solo acierto de diferencia equivale a 0,67 pp de exactitud global. El empate observado
describe estas corridas. Para estimar la variabilidad del efecto de Dropout habría que
repetir ambos entrenamientos con más semillas.

## Definiciones y archivos

Las matrices cuentan imágenes y cada fila suma el soporte de la clase en el manifiesto.
Para cada clase, VP es la diagonal, FN el resto de la fila, FP el resto de la columna y VN
los ejemplos restantes.

| Métrica | Cálculo |
| --- | --- |
| Exactitud global multiclase | Suma de la diagonal / N |
| Exactitud uno contra el resto | (VP + VN) / N |
| Sensibilidad | VP / (VP + FN) |
| Especificidad | VN / (VN + FP) |
| Precisión | VP / (VP + FP) |

Los promedios macro son medias aritméticas de las ocho clases. Si un denominador vale cero,
la métrica de esa clase se fija en 0 y se incluye en el promedio. En estas corridas todos
los denominadores fueron positivos. Los CSV expresan las métricas como proporciones y las
diferencias como puntos porcentuales.

- [Predicciones por imagen](predictions.csv) y matrices de [MobileNetV2 con Dropout](confusion_dropout_0.5.csv),
  [MobileNetV2 sin Dropout](confusion_dropout_0.0.csv) y [ResNet-18](confusion_resnet18.csv).
- [Métricas por clase](class_metrics.csv), [exactitud global y promedios macro](summary.csv)
  y [diferencias frente a MobileNetV2 con Dropout 0,5](deltas_pp.csv).
- [Procedencia de los checkpoints y épocas seleccionadas](evaluation.json).
