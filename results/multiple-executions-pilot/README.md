# Piloto de repetición de los diez modelos

Se evaluaron los diez modelos de `paper/CISIS0756-v2.tex` con las semillas 111–120 y los hiperparámetros publicados, sin volver a ejecutar la búsqueda en rejilla. El piloto sigue la evaluación común del cuaderno `experimentation.ipynb` (revisión `d38402b`): **12.500 flujos por modelo y semilla**, 6.250 de cada clase.

## Protocolo

- Corte fijo por `FIRST_SWITCHED`: `2024-07-15 10:05:29`. Los flujos de entrenamiento son anteriores al corte; los de evaluación son del corte en adelante. Las 6.250 anomalías de cada periodo se usaron completas y se mantienen fijas entre semillas.
- Para cada semilla se inicializó `numpy.random.default_rng(seed)`. Se muestrearon sin reemplazo 101.000 índices de los 190.011 benignos anteriores al corte. Los primeros 100.000 se utilizaron para los modelos no supervisados y Exact Match; los modelos supervisados usaron los primeros 93.750 más las anomalías de entrenamiento. Los 1.000 benignos restantes se reservaron para ajustar el escalador del OCSVM online.
- Con el mismo generador se muestrearon sin reemplazo 6.250 benignos de los 31.052 disponibles a partir del corte. Se concatenaron después de las anomalías de prueba ordenadas por fecha y se permutó el conjunto. Esta misma prueba se usó para los diez modelos. El OCSVM online recibió los flujos en ese orden permutado, como en el cuaderno, y se actualizó únicamente con los flujos que predijo como benignos.
- Se usó la semilla de la repetición como `random_state` en Decision Tree, Random Forest, Extra Trees, Logistic Regressor y LSVC. Las varianzas recogen conjuntamente cambios de muestreo y, cuando aplica, del orden de los flujos o de la aleatoriedad del estimador. No estiman la variabilidad ante nuevas anomalías.

Entorno: NumPy 2.4.4, pandas 2.3.3, River 0.23.0, scikit-learn 1.8.0. SHA-256 de `dataset/dataset_anonymized.csv`: `f2737f1446736e2049b5f5b9976814b3e6f6e41ea5e420bedde66b4b0eddd17a`.

## Resultados

- [`per_seed.csv`](per_seed.csv): 100 filas con la matriz de confusión y cinco métricas por modelo y semilla.
- [`summary.csv`](summary.csv): 50 filas con media, varianza muestral (divisor `n − 1`), desviación típica y rango por modelo y métrica. Las métricas se expresan como proporciones.

| Modelo | F1 medio | Varianza muestral de F1 |
|---|---:|---:|
| Exact Match Detector | 0.774305 | 1.634374e-05 |
| Decision Tree Classifier | 0.998430 | 4.435646e-07 |
| KNN | 0.825477 | 9.618821e-06 |
| Random Forest | 0.925379 | 3.382344e-04 |
| Extra Trees | 0.692513 | 1.145572e-04 |
| Logistic Regressor | 0.613726 | 6.199675e-06 |
| LSVC | 0.584061 | 3.422758e-05 |
| Local Outlier Factor | 0.748012 | 8.257066e-04 |
| OCSVM (batch) | 0.178133 | 5.504099e-05 |
| OCSVM (online) | 0.980805 | 2.287892e-04 |

Decision Tree obtuvo el mayor F1 medio y la menor varianza de F1. El OCSVM online fue segundo en F1 medio, con un rango de 0.939283 a 0.990177 y un FPR medio de 0.021072. LOF tuvo la mayor varianza de F1.

La tabla actual del artículo usa 25.000 flujos de evaluación para Exact Match y los no supervisados. En particular, el artículo reporta F1 = 0.9437 para el OCSVM batch, frente a 0.178133 en el piloto. Como comprobación, al volver a ejecutar las celdas del OCSVM batch del cuaderno con sus particiones originales de prueba común se obtuvo F1 = 0.182473. La diferencia persiste sin el remuestreo del piloto; hace falta reconciliar ambos protocolos antes de actualizar la tabla del artículo.
