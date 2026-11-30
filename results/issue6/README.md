# Benchmark de MobileNetV2 y ResNet-18 en CPU

Medición en un **Intel Core i7-13620H de 13.ª generación** con 10 núcleos y 16 procesadores
lógicos. Se usó Debian 13, Python 3.13.5, PyTorch 2.8.0+cu128 y torchvision 0.23.0+cu128.
La ejecución usó CPU, FP32, cuatro hilos intraoperación y uno interoperación.

| Modelo | Exactitud global en prueba | Parámetros totales | Parámetros entrenables | Mediana (ms/imagen) | P25 | P75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 con Dropout 0,5 | 149/150 (99,33 %) | 2.234.120 | 2.234.120 | 6,261 | 6,193 | 6,385 |
| ResNet-18 | 149/150 (99,33 %) | 11.180.616 | 11.180.616 | 12,983 | 12,769 | 13,207 |

MobileNetV2 con Dropout 0,5 tuvo **52 % menos latencia mediana y 80 % menos parámetros**
en este protocolo. Ambos modelos tuvieron la misma exactitud en las 150 imágenes de la
[partición evaluada](../issue5/README.md#independencia-entre-entrenamiento-y-prueba).
La comparación de latencia corresponde al lote, la precisión y el equipo medidos.
Se midió primero MobileNetV2 y luego ResNet-18 en una sola sesión. Alternar el orden
en varias sesiones permitiría evaluar la variación entre ejecuciones.

![Parámetros totales y latencia en CPU](../../docs/figures/model_comparison.svg)

## Protocolo y procedencia

Los SHA-256 de ambos checkpoints y sus configuraciones coincidieron con el
[registro de la issue #5](../issue5/evaluation.json). La exactitud se tomó de la
[tabla de esa evaluación](../issue5/summary.csv). El benchmark mide latencia y reutiliza
esas exactitudes para los mismos pesos.

Cada modelo produjo ocho logits finitos por imagen en las pasadas de calentamiento. Los
parámetros entrenables se contaron con toda la red descongelada, como en el ajuste fino de
las issues #3 y #4. Ambas corridas usaron Adam con tasa inicial `1e-5` durante 20 épocas de
ajuste fino desde la época global 11 y seleccionaron la época 30. La inferencia se ejecutó
en modo evaluación y con los gradientes desactivados.

Las redes recibieron la misma secuencia de 120 imágenes de prueba en orden del manifiesto,
preprocesadas con el cargador de la issue #2 en lotes RGB de 1 × 3 × 224 × 224. Las primeras 20
sirvieron de calentamiento y las 100 siguientes se midieron una vez por modelo. La lectura de
imágenes, la transformación y la carga de pesos se completaron antes de cronometrar. El reloj
`perf_counter_ns` midió cada llamada al modelo hasta obtener sus logits en CPU.

El script volvió a leer el CSV de latencias y verificó los 100 índices y las mismas 100 imágenes
en ambos modelos. La mediana se calcula directamente de esas muestras y P25 y P75 usan
interpolación lineal con `statistics.quantiles(n=4, method="inclusive")`. La tabla muestra
tres decimales y los CSV conservan la precisión de las mediciones.

- [Configuración, hardware, versiones y hashes](benchmark.json).
- [200 latencias individuales en ms/imagen](latencies.csv).
- [Tabla en CSV](summary.csv).

## Reproducción

Desde la raíz del proyecto, con el dataset y las corridas completas en las rutas del
README principal, ejecuta este comando para repetir la medición en una carpeta nueva.

```bash
.venv/bin/python scripts/benchmark_models.py --output runs/issue6-replica
```
