# Figuras del experimento

| Figura | PDF para LaTeX | SVG |
| --- | --- | --- |
| Parámetros totales y latencia mediana en CPU, con P25 y P75 | [PDF](model_comparison.pdf) | [SVG](model_comparison.svg) |
| Convolución separable en profundidad | [PDF](depthwise_separable.pdf) | [SVG](depthwise_separable.svg) |
| Bloque residual invertido y cuello de botella lineal | [PDF](inverted_residual.pdf) | [SVG](inverted_residual.svg) |

La comparación usa el [benchmark registrado](../../results/issue6/README.md). Los esquemas
siguen el [notebook de arquitectura](../../notebooks/mobilenetv2.ipynb). Las [curvas
de pérdida](../../results/issue5/loss_curves.svg) y las [matrices de
confusión](../../results/issue5/confusion_matrices.svg) están en la evaluación.

Desde la raíz del repositorio, con las dependencias de evaluación instaladas, genera
los tres PDF y la figura con la foto del error compartido usando el dataset local.

```bash
python scripts/plot_presentation_figures.py --format pdf --dataset-dir data/raw/mangoleafbd
```

El resultado queda en `runs/figuras-presentacion/`. La figura `shared_error.pdf` comprueba
la etiqueta, la partición de prueba y el hash de la foto frente al manifiesto. La foto
pertenece a MangoLeafBD v1 y conserva su atribución y licencia CC BY-NC 3.0.
Omite `--dataset-dir` para generar solo la comparación y los esquemas a partir del repositorio.
