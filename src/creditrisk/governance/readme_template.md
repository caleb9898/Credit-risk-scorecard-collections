<!-- Archivo generado por creditrisk.governance.readme a partir de reports/metrics/*.json. No editar a mano: el texto está en src/creditrisk/governance/readme_template.md. -->
# Scorecard de riesgo crediticio y estrategia de cobranza

Flujo completo de riesgo de crédito minorista sobre datos públicos de tarjetas de crédito:
probabilidad de default (PD), scorecard, pérdida esperada, interpretabilidad, estabilidad, equidad y
priorización de cobranza. Es una **demostración metodológica**, no un modelo de producción.

## El problema
Un banco tiene cuentas de tarjeta de crédito vigentes y una capacidad limitada para actuar antes de que
caigan en default. El proyecto responde tres preguntas:
1. ¿Qué cuentas tienen más riesgo de caer en default el mes siguiente?
2. ¿Cuánta pérdida se puede esperar, y cuánto de esa cifra depende de supuestos?
3. Si solo se puede contactar a una parte de las cuentas, ¿por cuáles empezar?

## Datos
*Default of Credit Card Clients* (UCI): ${n_rows} cuentas de un banco de Taiwán, con seis meses de
estados de pago, facturas y pagos (abril a septiembre de 2005) y el default de octubre. La tasa de
default es ${default_rate}. Se separaron ${n_train} cuentas para entrenar (train) y ${n_test} para la
evaluación final (test). El detalle y las particularidades están en [`docs/DATA.md`](docs/DATA.md).

## Método
| Etapa | Qué se hizo | Dónde verlo |
|---|---|---|
| Datos | Calidad, anomalías de los códigos de pago, partición fija | [01](notebooks/01_eda.ipynb) |
| Variables | Binning monótono con WOE, IV y alarma de fuga de información | [02](notebooks/02_woe_iv_binning.ipynb) |
| PD | Regresión logística (campeón) y LightGBM (retador), con un criterio de reemplazo fijado antes de evaluar el retador en test | [03](notebooks/03_pd_model_logistic.ipynb), [04](notebooks/04_model_comparison_gbm.ipynb) |
| Scorecard | Tabla de puntos y bandas de riesgo a partir de la logística | [05](notebooks/05_scorecard_scaling.ipynb) |
| Interpretabilidad | SHAP para LightGBM y códigos de razón para el scorecard | [06](notebooks/06_shap_interpretability.ipynb) |
| Pérdida esperada | PD × EAD × LGD, con EAD y LGD supuestas y su sensibilidad | [07](notebooks/07_ead_lgd_expected_loss.ipynb) |
| Cobranza | Roll rates observados, reglas de prioridad y simulación del contacto | [08](notebooks/08_rollrate_collections_strategy.ipynb) |
| Estabilidad y estrés | PSI/CSI, deriva simulada y estrés de la PD | [09](notebooks/09_psi_monitoring.ipynb), [10](notebooks/10_stress_test.ipynb) |
| Equidad | Desempeño y calibración por sexo, edad, educación y estado civil | [11](notebooks/11_fairness_audit.ipynb) |
| Impacto de negocio | Punto de corte según costos, capacidad y metas de recall | [12](notebooks/12_business_impact.ipynb) |

El método completo está en [`docs/methodology.md`](docs/methodology.md), y cada decisión, con sus
alternativas, en [`docs/DECISIONS.md`](docs/DECISIONS.md) (ADR-001 a ADR-023).

## Resultados
Entre paréntesis, intervalos del 95%.

### Modelos de PD (test)
| Medida | LightGBM | Logística (scorecard) | Diferencia pareada |
|---|---|---|---|
| AUC | ${gbm_auc} | ${logistic_auc} | ${auc_gap} |
| KS | ${gbm_ks} | ${logistic_ks} | ${ks_gap} |

- LightGBM cumplió el criterio fijado de antemano y es la PD principal del proyecto. La ventaja en KS no es
  concluyente: su intervalo incluye el cero.
- Su PD media en test es ${gbm_mean_pd}, frente a ${test_default_rate} de default observado, con una
  pendiente de calibración de ${gbm_slope} (ideal: 1).
- El estado de pago de septiembre quedó fuera de los modelos porque puede contener información del
  resultado (ADR-009). Tiene un precio visible: en la logística, incluirlo subiría el AUC de test en
  ${status_gap}.

### Scorecard
La logística se convirtió en una tabla de puntos con ${n_bands} bandas. En test, la tasa de default baja de
${band_first} en la banda 1 a ${band_last} en la banda ${n_bands}. El scorecard distingue bien el riesgo
alto y poco el bajo: no hay diferencia concluyente entre las bandas ${unclear_bands}.

![Distribución del puntaje y tasa de default por banda, en train](reports/figures/scorecard_distribution_and_bands.png)

### Punto de corte (train, con PD fuera de fold)
Al marcar el ${capacity} de las cuentas con mayor PD se captura el ${recall} de los defaults. Las
cuentas sin marcar tienen una tasa de default de ${rate_unflagged}, frente a ${rate_all} en toda la cartera.

![Defaults capturados y tasa de default de las cuentas sin marcar](reports/figures/policy_tradeoff.png)

**SIMULACIÓN:** si actuar a tiempo sobre una cuenta que caería en default vale ${cost_ratio} veces lo que
cuesta una falsa alarma (SUPUESTO), el modelo ahorra el equivalente a ${saving} falsas alarmas por cada mil
cuentas frente a la mejor regla sin modelo. El resultado depende del supuesto (se probaron
${ratio_grid}): con ${ratio_last} veces, el ahorro es ${saving_last} y no se distingue de cero.

### Cobranza
**Lo observado (train, con PD fuera de fold):**
- De abril a agosto, el ${cure_rate} de las cuentas con un atraso de 1 o 2 meses pasa a un estado sin
  atraso al mes siguiente, y el ${worsen_rate} empeora.
- Con capacidad para contactar al ${capacity} de las cuentas, priorizar por PD alcanza al ${capture_pd} de
  los defaults, y priorizar por el tramo de mora de agosto, al ${capture_bucket}: una diferencia de
  ${capture_gain} puntos porcentuales. La PD usa además la factura y el pago de septiembre, así que las dos
  reglas no parten de la misma información.

![Defaults capturados según la capacidad de contacto](reports/figures/capture_curves.png)

**SIMULACIÓN:** el efecto de un contacto no se puede medir con estos datos. Si evitara entre el
${effect_low} y el ${effect_high} de los defaults contactados (SUPUESTO), el costo de equilibrio por
contacto, en promedio de la campaña, iría de NT$$ ${break_even_low} a NT$$ ${break_even_high} según el
efecto y la capacidad. Usa el CCF y la LGD supuestos de la sección siguiente.

### Pérdida esperada
Con un CCF de ${ccf} y una LGD de ${lgd} (**SUPUESTOS**, no estimaciones), la pérdida esperada de las
cuentas de train por el default de un mes es de NT$$ ${el} millones, el ${el_rate} de la exposición. Al
variar el CCF de ${ccf_range} y la LGD de ${lgd_range}, va de ${el_low} a ${el_high} millones: cambia
${el_times} veces solo por los supuestos. Ese rango, y no la cifra central, es el resultado.

### Equidad
El sexo, la edad, la educación y el estado civil no son variables de los modelos. Aun así, la PD de LightGBM
tiene diferencias claras de calibración en ${n_clear} de los ${n_groups} grupos analizados, después de
ajustar por comparaciones múltiples. No se corrigieron, y la auditoría no es una evaluación de
cumplimiento. El detalle está en la [model card](reports/model_card.md).

## Qué distingue a este proyecto
- **Una capa de cobranza con datos observados.** Los roll rates salen de las transiciones mensuales reales
  de las cuentas, y lo observado se reporta aparte de lo simulado.
- **El test se usó una sola vez por modelo final**, y el criterio para reemplazar al campeón se escribió
  antes de evaluar el retador. Nada se cambió después de ver los resultados. Un test automático limita qué
  archivos pueden cargar esos datos.
- **Cada resultado de este README tiene origen.** Se genera desde `reports/metrics/*.json`, donde cada
  archivo guarda el commit, la semilla, el hash de los datos y las versiones de las librerías.
- **Lo supuesto no se presenta como medido.** Va rotulado SUPUESTO o SIMULACIÓN y con su sensibilidad.

## Limitaciones
- **Un solo banco, un solo país, 2005.** Los resultados no se trasladan a una cartera actual.
- **Sin validación fuera de tiempo:** los datos no traen fechas de originación. El test mide el desempeño en
  la misma foto, no en el futuro.
- **EAD y LGD supuestas:** no hay saldo al momento del default ni recuperaciones.
- **Sin inferencia de rechazados:** solo hay cuentas ya otorgadas, así que el modelo no sirve para aprobar
  solicitudes.
- **El default es a un mes** y la fuente no explica cómo se definió ni cómo se eligieron las cuentas. La tasa
  de default no se puede leer como la de la cartera del banco.
- **Los códigos de pago tienen anomalías** y parte de su significado es un SUPUESTO (ADR-008).
- **Los resultados de train con PD fuera de fold** pueden ser algo optimistas: los hiperparámetros se
  eligieron con los mismos folds.

## Cómo reproducirlo
Se necesita Python 3.10 o superior y Git. Los datos están incluidos en el repositorio.

```bash
git clone https://github.com/caleb9898/Credit-risk-scorecard-collections.git
cd Credit-risk-scorecard-collections
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]" -c requirements-lock.txt   # las versiones exactas del proyecto
make data-check FILE=default_of_credit_card_clients.xls
make check                       # estilo y tests
make notebooks                   # ejecuta todos los notebooks y vuelve a escribir las métricas
```

Sin `make` (por ejemplo, en Windows con PowerShell):

```powershell
python -m pip install -e ".[dev]" -c requirements-lock.txt
python -m creditrisk.data.schema data/raw/default_of_credit_card_clients.xls
ruff check .; ruff format --check .; pytest
Get-ChildItem notebooks/*.ipynb | ForEach-Object {
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False $$_.FullName
}
```

Se comprobó en dos clones limpios con entornos nuevos (Windows, Python ${clone_python}). En los dos, los
${n_notebooks} notebooks corren sin errores
([`docs/evidence/reproducibility_check.json`](docs/evidence/reproducibility_check.json)):
- **Con las versiones exactas** de [`requirements-lock.txt`](requirements-lock.txt), los ${n_rerun} archivos de
  métricas que los notebooks vuelven a escribir tienen los mismos valores que los publicados.
- **Con las versiones más recientes** de las librerías (`make install`), ${n_identical_latest} de
  ${n_rerun_latest} archivos son idénticos y el resto tiene diferencias pequeñas: solo ${n_visible_latest}
  valores cambian al tercer decimal, ninguno de ellos citado en este README.

Las versiones exactas corresponden a Python 3.13; con otra versión de Python, usa `make install` o el mismo
comando sin `-c requirements-lock.txt`. En otro sistema operativo no se ha comprobado.

## App de demostración
```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```
Puntúa a un cliente hipotético con el scorecard y muestra su PD, su banda y sus códigos de razón. Se probó en
local; no está publicada en línea.

## Etapa en PySpark
Las variables y la puntuación en lote también están escritas en PySpark
([`src/creditrisk/spark/`](src/creditrisk/spark)). **Spark corrió en modo local, en una sola máquina**: eso
muestra que el pipeline se puede llevar a Spark, no cómo rinde a escala. Las ${n_spark_features} variables,
los puntajes y las bandas coinciden con los de pandas en las ${n_spark_rows} cuentas de train
([paridad](reports/metrics/spark_parity.json), [registro](docs/evidence/spark_local_run.json)).

```bash
pip install -e ".[spark]"        # necesita Java 17 o superior
python -m creditrisk.spark.run
pytest -m spark
```

## Estructura
```
app/                 app en Streamlit
artifacts/final/     tabla de puntos del scorecard y LightGBM congelado
config/              parámetros del proyecto y supuestos
data/                datos crudos y partición train/test
docs/                datos, decisiones, metodología y evidencia
notebooks/           análisis, uno por etapa
reports/             métricas, figuras y model card
src/creditrisk/      código del proyecto
tests/               tests
```

## Cita de los datos
Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive
accuracy of probability of default of credit card clients. *Expert Systems with Applications*,
36(2), 2473–2480. Datos bajo licencia CC BY 4.0, según la página del dataset en UCI.

## Autor y licencia
Caleb Samaniego Granados — Lima, Perú. Código bajo [licencia MIT](LICENSE).
