<!-- Archivo generado por creditrisk.governance.model_card a partir de reports/metrics/*.json. No editar a mano. -->
# Model card — PD de tarjetas de crédito (versión 1.0)

**Responsable:** Caleb Samaniego. **Estado:** versión 1.0 de un proyecto de portafolio, no un modelo en
producción. **Decisiones:** `docs/DECISIONS.md` (ADR-001 a ADR-023).

> Esta model card **no es una evaluación de cumplimiento** de ninguna norma o regulación. Describe el
> modelo, sus resultados y sus límites para que un lector pueda juzgarlo.

## 1. Uso previsto
- **Para qué:** estimar la probabilidad de que una cuenta de tarjeta de crédito caiga en default el mes
  siguiente (PD a un mes), ordenar cuentas por riesgo y alimentar ejercicios de pérdida esperada,
  priorización de cobranza y monitoreo.
- **Usuarios:** analistas de riesgo que revisen el método; no clientes ni decisiones automáticas.
- **Usos no previstos:** aprobar o rechazar solicitudes de crédito (el modelo usa historial de pago de
  cuentas existentes), fijar provisiones contables o capital (horizonte de un mes, pérdida con supuestos)
  o aplicarlo a otra cartera, país o época sin volver a validarlo.

## 2. Datos
- UCI "Default of Credit Card Clients": ${n_rows} cuentas de un banco de Taiwán, de abril a septiembre de
  2005, con el default de octubre (`docs/DATA.md`). Tasa de default en train: ${default_rate}.
- Partición aleatoria estratificada: ${n_train} cuentas de entrenamiento y ${n_test} de test. No hay
  dimensión temporal, así que **no hay validación fuera de tiempo** (ADR-003).
- `SEX` y `MARRIAGE` no son variables del modelo (ADR-002). `AGE` y `EDUCATION` podían serlo con una
  justificación escrita (ADR-002) y quedaron fuera (ADR-011). Las cuatro se usan solo en la auditoría de
  equidad.

## 3. Modelos
- **PD principal: LightGBM** con ${n_gbm_inputs} variables de límite, utilización, razón de pago e
  historial de atraso (ADR-013). Cumplió el criterio fijado para reemplazar al campeón logístico.
- **Scorecard: regresión logística con WOE** y ${n_logistic_inputs} variables (ADR-012), convertida en una
  tabla de puntos con ${n_bands} bandas (ADR-014). Es la versión auditable y la que se usa para explicar
  puntajes.

## 4. Desempeño en test (evaluado una sola vez por modelo)
| Medida | Valor (IC 95%) |
|---|---|
| AUC LightGBM | ${gbm_auc} |
| KS LightGBM | ${gbm_ks} |
| AUC logística (scorecard) | ${logistic_auc} |
| Diferencia de AUC, LightGBM − logística | ${auc_difference} |

Estimaciones puntuales, sin intervalo:
- Calibración de LightGBM en test: PD media ${gbm_mean_pd} frente a una tasa de default de
  ${test_default_rate}; pendiente de calibración ${gbm_slope}.
- Al marcar el ${gbm_flag_share} de las cuentas con mayor PD, LightGBM captura el ${gbm_recall_20} de los
  defaults, con una precisión de ${gbm_precision_20}.
- La tasa de default de las bandas del scorecard en test baja de ${band_1_rate} en la banda 1 a
  ${band_last_rate} en la banda ${n_bands}; ${band_caveat}

## 5. Equidad (PD fuera de fold en train; hallazgos, no conclusiones legales)
Por grupo de cada atributo, con la PD de LightGBM y un punto de operación que marca el ${flag_share} de
la cartera (detalle con intervalos en `notebooks/11_fairness_audit.ipynb`). La calibración se prueba en
${n_groups} grupos a la vez, así que cada diferencia se clasifica después de ajustar los p-valores por
comparaciones múltiples (Holm): "clara" si sigue siendo significativa al 5% y "marginal" si solo lo es
sin el ajuste.

${fairness_lines}

- Con la logística, la única brecha de AUC cuyo intervalo excluye el cero es ${logistic_auc_gaps}.
- La tasa de marcado sigue a la tasa de default del grupo: por educación, se marca al ${flag_low} de
  ${flag_low_group} (tasa de default ${flag_low_rate}) y al ${flag_high} de ${flag_high_group}
  (${flag_high_rate}). Cuando las tasas de default difieren y la predicción no es perfecta, no se pueden
  tener a la vez una PD calibrada dentro de cada grupo y tasas de error iguales entre grupos (Kleinberg,
  Mullainathan y Raghavan, 2016; Chouldechova, 2017).
- Un clasificador separado que usa las variables del modelo predice la pertenencia a los grupos solo en
  parte: AUC de ${proxy_sex} para el sexo y de ${proxy_max} como máximo (${proxy_max_group}). Excluir un
  atributo no elimina toda su información.
- Los modelos no se cambiaron por estos resultados.

## 6. Punto de corte e implementación
- **Punto de corte** (PD de LightGBM fuera de fold en train, ADR-020). Marcar el ${policy_share} de las
  cuentas con mayor PD captura el ${policy_recall} de los defaults; las cuentas sin marcar tienen una tasa
  de default de ${policy_rate_unflagged}. No hay un corte recomendado: depende de la capacidad y de cuánto
  valga actuar a tiempo.
- **SIMULACIÓN:** si la PD está calibrada, ese corte es el de menor costo cuando actuar sobre una cuenta que
  caería en default vale ${policy_implied_ratio} falsas alarmas. Ese valor no se observa en los datos.
- **App de demostración** (ADR-021): puntúa a un cliente hipotético con el scorecard logístico, no con la PD
  principal. No sirve para decidir créditos.
- **PySpark** (ADR-022): las ${n_spark_features} variables candidatas y el puntaje del scorecard coinciden
  con los de pandas en las ${n_spark_rows} cuentas de train. Spark corrió en modo local, en una sola
  máquina: no muestra desempeño a escala. LightGBM no se llevó a Spark.

## 7. Supuestos
- La pérdida esperada usa una EAD aproximada con CCF ${ccf} y una LGD de ${lgd}: son **SUPUESTOS**, no
  estimaciones (ADR-004, ADR-015), y se reportan con grillas de sensibilidad.
- El efecto del contacto de cobranza, los multiplicadores de estrés y el valor de actuar a tiempo son
  **SUPUESTOS** usados en **SIMULACIÓN** (ADR-017, ADR-018, ADR-020).

## 8. Límites conocidos
- Un solo banco, una sola foto de 2005 y un default a un mes cuya definición la fuente no documenta.
- Sin validación fuera de tiempo; la estabilidad entre train y test (PSI máximo ${psi_test}) solo
  confirma que la partición es aleatoria.
- Los códigos de atraso de septiembre tienen anomalías (ADR-008) y el retraso de septiembre se excluyó
  por riesgo de fuga (ADR-009).
- Las diferencias de calibración entre grupos de la sección 5 no se corrigieron.

## 9. Monitoreo propuesto (ADR-018; umbrales que son reglas de práctica, sin cita)
- PSI de la PD y CSI de las variables: vigilar desde ${psi_watch}, actuar desde ${psi_action}.
- Revisar si el AUC cae más de ${auc_drop} frente al de desarrollo.
- Recalibrar si los defaults observados se alejan de los esperados más que ±${calibration_z} desviaciones.
- Pendiente: frecuencia, muestra mínima y calibración por banda y por grupo.
