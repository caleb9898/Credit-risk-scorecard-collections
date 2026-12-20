<!-- Archivo generado por creditrisk.governance.model_card a partir de reports/metrics/*.json. No editar a mano. -->
# Model card — PD de tarjetas de crédito (borrador)

**Responsable:** Caleb Samaniego. **Estado:** borrador de un proyecto de portafolio, no un modelo en
producción. **Decisiones:** `docs/DECISIONS.md` (ADR-001 a ADR-019).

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
- `SEX` y `MARRIAGE` no son variables del modelo (ADR-002); `AGE` y `EDUCATION` también quedaron fuera
  (ADR-002, ADR-011). Las cuatro se usan solo en la auditoría de equidad.

## 3. Modelos
- **PD principal: LightGBM** con 20 variables de límite, utilización, razón de pago e historial de atraso
  (ADR-013). Cumplió el criterio fijado para reemplazar al campeón logístico.
- **Scorecard: regresión logística con WOE** y 5 variables, convertida en una tabla de puntos con
  7 bandas (ADR-012, ADR-014). Es la versión auditable y la que se usa para explicar puntajes.

## 4. Desempeño en test (evaluado una sola vez por modelo)
| Medida | Valor (IC 95%) |
|---|---|
| AUC LightGBM | 0.744 (0.728 a 0.759) |
| KS LightGBM | 0.368 (0.345 a 0.402) |
| AUC logística (scorecard) | 0.719 (0.703 a 0.736) |
| Diferencia de AUC, LightGBM − logística | 0.025 (0.017 a 0.033) |

- Calibración de LightGBM en test: PD media 21.8% frente a una tasa de default de
  22.1%; pendiente de calibración 0.99.
- Al marcar el 20% de las cuentas con mayor PD, LightGBM captura el 47.0% de los defaults, con
  una precisión de 52.0%.
- Las bandas del scorecard ordenan el riesgo en test: la tasa de default va de 63.3% en la banda
  1 a 10.1% en la banda 7.

## 5. Equidad (PD fuera de fold en train; hallazgos, no conclusiones legales)
Por grupo de cada atributo, con la PD de LightGBM y un punto de operación que marca el 20% de
la cartera (detalle con intervalos en `notebooks/11_fairness_audit.ipynb`):

- **Edad:** AUC de 0.729 (50+ años) a 0.750 (40-49 años); recall al marcar el 20% de 44.0% a 49.5%; observados / esperados fuera de la banda en 21-29 años (0.95), 40-49 años (1.06), 50+ años (1.08).
- **Educación:** AUC de 0.686 (otros) a 0.746 (secundaria); recall al marcar el 20% de 13.0% a 52.6%; observados / esperados fuera de la banda en otros (0.39). Grupo pequeño (otros, 355 cuentas y 23 defaults): cifras muy inciertas.
- **Estado civil:** AUC de 0.691 (otros) a 0.746 (casados); recall al marcar el 20% de 37.7% a 47.5%; observados / esperados fuera de la banda en casados (1.08), solteros (0.94). Grupo pequeño (otros, 300 cuentas y 69 defaults): cifras muy inciertas.
- **Sexo:** AUC de 0.742 (hombres) a 0.744 (mujeres); recall al marcar el 20% de 45.8% a 47.8%; observados / esperados fuera de la banda en mujeres (0.97), hombres (1.04).

- La tasa de marcado y el recall siguen sobre todo a la tasa de default de cada grupo: un grupo con más
  defaults recibe más marcas. Cuando las tasas de default difieren, no se pueden igualar a la vez la
  calibración, las tasas de error y la tasa de marcado entre grupos (Kleinberg, Mullainathan y Raghavan,
  2016; Chouldechova, 2017).
- Las variables del modelo predicen la pertenencia a los grupos solo en parte: el AUC de predecir el sexo
  con ellas es 0.607, y el mayor entre todos los grupos es 0.683 (educación: posgrado). Excluir un atributo no
  elimina toda su información.
- Los modelos no se cambiaron por estos resultados.

## 6. Supuestos
- La pérdida esperada usa una EAD aproximada con CCF 50.0% y una LGD de 55.0%: son **SUPUESTOS**, no
  estimaciones (ADR-004, ADR-015), y se reportan con grillas de sensibilidad.
- El efecto del contacto de cobranza y los multiplicadores de estrés son supuestos de simulación
  (ADR-017, ADR-018).

## 7. Límites conocidos
- Un solo banco, una sola foto de 2005 y un default a un mes cuya definición la fuente no documenta.
- Sin validación fuera de tiempo; la estabilidad entre train y test (PSI máximo 0.003) solo
  confirma que la partición es aleatoria.
- Los códigos de atraso de septiembre tienen anomalías (ADR-008) y el retraso de septiembre se excluyó
  por riesgo de fuga (ADR-009).
- Las diferencias de calibración entre grupos de la sección 5 no se corrigieron.

## 8. Monitoreo propuesto (ADR-018)
- PSI de la PD y CSI de las variables: vigilar desde 0.1, actuar desde 0.25.
- Revisar si el AUC cae más de 0.03 frente al de desarrollo.
- Recalibrar si los defaults observados se alejan de los esperados más que la banda de ±1.96 desviaciones.
- Pendiente: frecuencia, muestra mínima y calibración por banda y por grupo.
