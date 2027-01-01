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
- UCI "Default of Credit Card Clients": 30,000 cuentas de un banco de Taiwán, de abril a septiembre de
  2005, con el default de octubre (`docs/DATA.md`). Tasa de default en train: 22.1%.
- Partición aleatoria estratificada: 24,000 cuentas de entrenamiento y 6,000 de test. No hay
  dimensión temporal, así que **no hay validación fuera de tiempo** (ADR-003).
- `SEX` y `MARRIAGE` no son variables del modelo (ADR-002). `AGE` y `EDUCATION` podían serlo con una
  justificación escrita (ADR-002) y quedaron fuera (ADR-011). Las cuatro se usan solo en la auditoría de
  equidad.

## 3. Modelos
- **PD principal: LightGBM** con 20 variables de límite, utilización, razón de pago e
  historial de atraso (ADR-013). Cumplió el criterio fijado para reemplazar al campeón logístico.
- **Scorecard: regresión logística con WOE** y 5 variables (ADR-012), convertida en una
  tabla de puntos con 7 bandas (ADR-014). Es la versión auditable y la que se usa para explicar
  puntajes.

## 4. Desempeño en test (evaluado una sola vez por modelo)
| Medida | Valor (IC 95%) |
|---|---|
| AUC LightGBM | 0.744 (0.728 a 0.759) |
| KS LightGBM | 0.368 (0.345 a 0.402) |
| AUC logística (scorecard) | 0.719 (0.703 a 0.736) |
| Diferencia de AUC, LightGBM − logística | 0.025 (0.017 a 0.033) |

Estimaciones puntuales, sin intervalo:
- Calibración de LightGBM en test: PD media 21.8% frente a una tasa de default de
  22.1%; pendiente de calibración 0.99.
- Al marcar el 20% de las cuentas con mayor PD, LightGBM captura el 47.0% de los
  defaults, con una precisión de 52.0%.
- La tasa de default de las bandas del scorecard en test baja de 63.3% en la banda 1 a
  10.1% en la banda 7; las diferencias entre las bandas 5 y 6 y entre las bandas 6 y 7 no son concluyentes (ADR-014).

## 5. Equidad (PD fuera de fold en train; hallazgos, no conclusiones legales)
Por grupo de cada atributo, con la PD de LightGBM y un punto de operación que marca el 20% de
la cartera (detalle con intervalos en `notebooks/11_fairness_audit.ipynb`). La calibración se prueba en
13 grupos a la vez, así que cada diferencia se clasifica después de ajustar los p-valores por
comparaciones múltiples (Holm): "clara" si sigue siendo significativa al 5% y "marginal" si solo lo es
sin el ajuste.

- **Edad:** AUC de 0.729 (50+ años) a 0.750 (40-49 años); recall al marcar el 20% de 44.0% a 49.5%; marginal en 21-29 años (0.95), 40-49 años (1.06), 50+ años (1.08).
- **Educación:** AUC de 0.686 (otros) a 0.746 (secundaria); recall al marcar el 20% de 13.0% a 52.6%; diferencia de calibración clara en otros (0.39). Grupo pequeño (otros, 355 cuentas y 23 defaults): su AUC y su recall son muy inciertos.
- **Estado civil:** AUC de 0.691 (otros) a 0.746 (casados); recall al marcar el 20% de 37.7% a 47.5%; diferencia de calibración clara en casados (1.08), solteros (0.94). Grupo pequeño (otros, 300 cuentas y 69 defaults): su AUC y su recall son muy inciertos.
- **Sexo:** AUC de 0.742 (hombres) a 0.744 (mujeres); recall al marcar el 20% de 45.8% a 47.8%; marginal en mujeres (0.97), hombres (1.04).

- Con la logística, la única brecha de AUC cuyo intervalo excluye el cero es la de 50+ años: -0.032 (-0.062 a -0.005).
- La tasa de marcado sigue a la tasa de default del grupo: por educación, se marca al 15.8% de
  posgrado (tasa de default 19.4%) y al 25.1% de secundaria
  (24.9%). Cuando las tasas de default difieren y la predicción no es perfecta, no se pueden
  tener a la vez una PD calibrada dentro de cada grupo y tasas de error iguales entre grupos (Kleinberg,
  Mullainathan y Raghavan, 2016; Chouldechova, 2017).
- Un clasificador separado que usa las variables del modelo predice la pertenencia a los grupos solo en
  parte: AUC de 0.607 para el sexo y de 0.681 como máximo (educación: posgrado). Excluir un
  atributo no elimina toda su información.
- Los modelos no se cambiaron por estos resultados.

## 6. Punto de corte e implementación
- **Punto de corte** (PD de LightGBM fuera de fold en train, ADR-020). Marcar el 20% de las
  cuentas con mayor PD captura el 46.7% (45.4% a 48.0%) de los defaults; las cuentas sin marcar tienen una tasa
  de default de 14.7%. No hay un corte recomendado: depende de la capacidad y de cuánto
  valga actuar a tiempo.
- **SIMULACIÓN:** si la PD está calibrada, ese corte es el de menor costo cuando actuar sobre una cuenta que
  caería en default vale 1.9 (1.8 a 2.0) falsas alarmas. Ese valor no se observa en los datos.
- **App de demostración** (ADR-021): puntúa a un cliente hipotético con el scorecard logístico, no con la PD
  principal. No sirve para decidir créditos.
- **PySpark** (ADR-022): las 24 variables candidatas y el puntaje del scorecard coinciden
  con los de pandas en las 24,000 cuentas de train. Spark corrió en modo local, en una sola
  máquina: no muestra desempeño a escala. LightGBM no se llevó a Spark.

## 7. Supuestos
- La pérdida esperada usa una EAD aproximada con CCF 50.0% y una LGD de 55.0%: son **SUPUESTOS**, no
  estimaciones (ADR-004, ADR-015), y se reportan con grillas de sensibilidad.
- El efecto del contacto de cobranza, los multiplicadores de estrés y el valor de actuar a tiempo son
  **SUPUESTOS** usados en **SIMULACIÓN** (ADR-017, ADR-018, ADR-020).

## 8. Límites conocidos
- Un solo banco, una sola foto de 2005 y un default a un mes cuya definición la fuente no documenta.
- Sin validación fuera de tiempo; la estabilidad entre train y test (PSI máximo 0.003) solo
  confirma que la partición es aleatoria.
- Los códigos de atraso de septiembre tienen anomalías (ADR-008) y el retraso de septiembre se excluyó
  por riesgo de fuga (ADR-009).
- Las diferencias de calibración entre grupos de la sección 5 no se corrigieron.

## 9. Monitoreo propuesto (ADR-018; umbrales que son reglas de práctica, sin cita)
- PSI de la PD y CSI de las variables: vigilar desde 0.1, actuar desde 0.25.
- Revisar si el AUC cae más de 0.03 frente al de desarrollo.
- Recalibrar si los defaults observados se alejan de los esperados más que ±1.96 desviaciones.
- Pendiente: frecuencia, muestra mínima y calibración por banda y por grupo.
