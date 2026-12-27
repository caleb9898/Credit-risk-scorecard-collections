# Scorecard de riesgo crediticio y estrategia de cobranza

> Estado: **en construcción.** Este README se escribe en la fase final, y cada número que aparezca
> en él saldrá de `reports/metrics/*.json`. Alcance y plan: [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md).

## Qué es este proyecto
Un flujo completo de riesgo crediticio minorista sobre el dataset de UCI *Default of Credit Card
Clients*: scorecard de PD (WOE/IV + regresión logística) con un modelo retador de gradient boosting,
marco de pérdida esperada con supuestos explícitos, interpretabilidad, monitoreo de estabilidad,
auditoría de equidad y una capa de cobranza con roll rates y priorización, construida a partir del
historial mensual de mora observado.

## Qué no es
Un modelo de producción. El dataset no tiene fechas de originación, recuperaciones ni solicitantes
rechazados, así que la validación fuera de tiempo, una LGD estimada y la inferencia de rechazados
quedan fuera del alcance. Ver [`docs/DATA.md`](docs/DATA.md).

## Cómo reproducirlo
```bash
make install
make data-check FILE="<nombre del archivo crudo>"
make check
make notebooks
```

## Etapa en PySpark
El pipeline de variables y la puntuación en lote también están escritos en PySpark
(`src/creditrisk/spark/`). **Spark corrió en modo local, en una sola máquina** (ADR-006): eso muestra
que el pipeline se puede llevar a Spark, no cómo rinde a escala. Resultado de la paridad con pandas:
[`reports/metrics/spark_parity.json`](reports/metrics/spark_parity.json); registro de la ejecución:
[`docs/evidence/spark_local_run.json`](docs/evidence/spark_local_run.json). Se corre con
`python -m creditrisk.spark.run` y se prueba con `pytest -m spark` (necesita Java y
`pip install -e ".[spark]"`).

## Cita de los datos
Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive
accuracy of probability of default of credit card clients. *Expert Systems with Applications*,
36(2), 2473–2480.

## Autor
Caleb Samaniego Granados — Lima, Perú.
