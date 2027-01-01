# Metodología

Este documento explica cómo se hizo cada etapa y por qué. No repite resultados: están en el
[README](../README.md), en los notebooks y en [`reports/metrics/`](../reports/metrics). Cada decisión, con
sus alternativas y limitaciones, está en [`DECISIONS.md`](DECISIONS.md); aquí se cita por su número (ADR).

## 1. Qué se predice y con qué información
El objetivo es la probabilidad de que una cuenta de tarjeta vigente caiga en default en octubre de 2005,
puntuada a fines de septiembre con seis meses de historia. La fuente no define "default" ni dice cómo eligió
las cuentas ([`DATA.md`](DATA.md)).

El archivo tampoco dice cuándo se registró cada columna. Un punto se resolvió con evidencia y otro se
trató con cautela:
- **Qué factura cancela cada pago.** Los pagos completos coinciden con el estado de cuenta del mes anterior
  mucho más que con el del mismo mes, así que cada pago se compara con la factura anterior (ADR-009).
- **El estado de pago de septiembre (`PAY_1`).** Tiene códigos que no encajan con los otros meses y un poder
  predictivo por encima del umbral de alarma. Podría ser solo información reciente o podría contener
  información de octubre; el archivo no permite saberlo. Quedó fuera de los modelos, y un modelo de
  sensibilidad muestra cuánto cambia el resultado al incluirlo (ADR-009, ADR-012).

Que las demás columnas, incluidas la factura y el pago de septiembre y la línea de crédito, se conocieran antes
de octubre es un **SUPUESTO** (ADR-009).

Los valores crudos casi no se tocan: solo se recodifican las categorías no documentadas de educación y estado
civil (ADR-008).

## 2. Partición y validación
- **Test:** 20% de las cuentas, estratificado por default. La partición está guardada en el repositorio y se
  reservó para la evaluación final (ADR-010).
- **Validación cruzada:** 5 folds estratificados con 3 repeticiones, solo sobre train. Todo lo que aprende de
  los datos (binning, WOE, selección de variables, ajuste) se repite dentro de cada fold (ADR-012).
- **Uso del test:** una evaluación por modelo final. El código se niega a evaluar una segunda versión, y un
  test automático falla si un archivo no autorizado carga el test o nombra sus resultados
  guardados. Al evaluar el retador se recalcularon las predicciones de la logística, para compararlos en las
  mismas cuentas. Hubo además dos
  lecturas que no evalúan un modelo nuevo: una confirmación de las bandas del scorecard (ADR-014) y una
  comparación de las variables, las PD y los puntajes de train y test, sin el default (ADR-018). Ejecutar de
  nuevo los notebooks, como en las pruebas de la sección 12, repite estas mismas evaluaciones con los modelos
  congelados.
- **PD fuera de fold:** los análisis posteriores (pérdida esperada, cobranza, equidad, punto de corte) usan
  train, con la PD que cada cuenta recibió de un modelo que no la vio al ajustarse.

No hay validación fuera de tiempo: los datos son una sola foto, sin fechas de originación (ADR-003).

## 3. Variables
Son 24 variables candidatas, calculadas con los datos de la propia cuenta: línea de crédito, utilización,
proporción pagada de cada factura, estado de pago de agosto y de septiembre, historial de atrasos, actividad,
edad y educación (ADR-011). El sexo y el estado civil se
excluyeron desde el inicio (ADR-002). La edad y la educación se evaluaron y también quedaron fuera, porque su
señal es débil y no justifica usar un atributo demográfico (ADR-011).

Para la logística, cada variable se agrupa en tramos y se reemplaza por su peso de evidencia (WOE). La
dirección del riesgo se declaró antes de calcular el WOE y el IV: por ejemplo, más atrasos no pueden bajar
el riesgo.
El valor de información (IV) sirve para descartar variables sin señal y para dar la alarma cuando una predice
demasiado bien. Otras cuatro variables del historial de atrasos también superan ese umbral y se mantuvieron,
porque el atraso previo predice bien el default por sí mismo (ADR-011).

## 4. Modelos de PD
**Campeón: regresión logística sobre WOE.** Se quitan primero las variables cuyo signo contradice al negocio
y luego las no significativas. No lleva regularización, para que los coeficientes y sus errores se puedan
interpretar (ADR-012).

**Retador: LightGBM.** Usa los valores originales, con la misma dirección de riesgo impuesta a las variables
numéricas. Los hiperparámetros se eligen al azar de una grilla declarada, con los mismos folds. El modelo
final se guardó como archivo antes de evaluarlo (ADR-013).

**Criterio de reemplazo.** Se escribió antes de evaluar el retador en test. LightGBM reemplaza a la logística
solo si su AUC es mayor en al menos 0.02, el intervalo pareado de la diferencia queda sobre cero y su
calibración es aceptable. Los umbrales son un juicio de este proyecto, no un estándar. Cuando se fijaron, el
resultado de la logística en test ya se conocía; el del retador, no.

**Reparto.** LightGBM es la PD principal. El scorecard sigue siendo logístico, porque una tabla de puntos
necesita un modelo aditivo.

**Qué se mide.** Discriminación (AUC y KS, con intervalos bootstrap), calibración (PD media frente a la
observada, pendiente, deciles) y captura al marcar a las cuentas de mayor PD. La comparación entre modelos es
pareada: usa las mismas cuentas remuestreadas.

## 5. Scorecard y explicaciones
La logística se reescribe como una tabla de puntos: 600 puntos equivalen a una PD de 20% y cada 50 puntos se
duplican los odds a favor de no caer en default. Más puntos es menos riesgo. Las bandas salen de una regla
fija aplicada a puntajes fuera de fold, que une bandas vecinas que no se distinguen (ADR-014).

Cada modelo se explica con lo que le corresponde (ADR-016):
- **Scorecard:** códigos de razón, es decir, los puntos que el cliente pierde frente al mejor tramo de cada
  variable. Son ilustrativos y no siguen ninguna norma de notificación.
- **LightGBM:** valores SHAP, también sumados por familia de variables, porque entre variables
  correlacionadas el reparto no es único. SHAP describe el modelo; no prueba causas.

## 6. Pérdida esperada
EL = PD × EAD × LGD. Solo la PD se estima. La exposición combina el saldo con una parte del crédito no usado
(CCF), y tanto el CCF como la LGD son **SUPUESTOS**, porque no hay saldo al momento del default ni
recuperaciones (ADR-004, ADR-015). Por eso el resultado que se reporta es la sensibilidad a esos supuestos.
La exposición en default predicha se contrasta con la observada, lo que no valida el CCF ni la LGD.

## 7. Cobranza
**Parte empírica.** Las matrices de roll rates cuentan cómo pasan las cuentas de un tramo de mora a otro cada
mes. El significado de algunos códigos es un SUPUESTO, y la transición a septiembre se muestra aparte por sus
anomalías. Después se comparan reglas para decidir a quién contactar primero (PD, tramo de mora, tramo y luego
PD, azar) según cuántos defaults de octubre alcanza cada una con la misma capacidad (ADR-017).

**Parte simulada.** Los datos no registran gestiones de cobranza, así que el efecto de un contacto no se puede
estimar. La **SIMULACIÓN** supone una grilla de efectos y calcula el costo por contacto con el que la campaña
quedaría en equilibrio. No supone un costo.

## 8. Punto de corte
El corte decide una acción preventiva sobre cuentas vigentes, no la aprobación de solicitudes. Se analiza
desde tres ángulos (ADR-020):
- **Capacidad:** qué se captura al marcar una parte fija de la cartera.
- **Meta de recall:** cuántas cuentas hay que marcar para alcanzar una parte de los defaults.
- **Costos (SIMULACIÓN):** qué umbral conviene según cuánto valga actuar a tiempo frente a una falsa alarma,
  que es un SUPUESTO.

Se muestran las curvas completas, sin recomendar un único punto.

## 9. Estabilidad y estrés
La comparación entre train y test (PSI y CSI) solo controla la partición, que es aleatoria. Como no hay deriva
en el tiempo que observar, se **simulan** cambios de mezcla y deterioros del default para ver qué indicador
los detecta (ADR-018). El estrés multiplica la PD media (multiplicadores: SUPUESTO) subiendo la PD
de todas las cuentas en log-odds, lo que conserva el orden, y mide
el efecto en la pérdida esperada. Los umbrales de la política de monitoreo son reglas de práctica, sin cita.

## 10. Equidad
Por sexo, edad, educación y estado civil se comparan discriminación, calibración, tasa de marcado y errores,
con un umbral común. Las pruebas de calibración se ajustan por comparaciones múltiples (Holm). Los modelos no
se modificaron por los resultados. Es una descripción de diferencias, no una evaluación de cumplimiento
(ADR-019). El resumen está en la [model card](../reports/model_card.md).

## 11. App y PySpark
- **App en Streamlit** (ADR-021): puntúa a un cliente hipotético con el mismo código del scorecard. No ajusta
  nada ni lee datos de clientes.
- **PySpark** (ADR-022): las variables y la puntuación en lote, reescritas con funciones nativas de Spark y
  comparadas celda por celda con pandas. Corrió en modo local, en una sola máquina.

## 12. Reproducibilidad
- Cada archivo de métricas guarda el commit, la semilla, el hash de los datos y las versiones de las librerías.
- El README y la model card se generan desde esos archivos, y un test falla si quedan desactualizados.
- `requirements-lock.txt` guarda las versiones exactas con las que se obtuvieron las cifras publicadas.
- Todos los notebooks se ejecutaron en dos clones limpios, uno con esas versiones y otro con las más
  recientes, y sus métricas se compararon con las publicadas (ADR-023,
  [evidencia](evidence/reproducibility_check.json)).
