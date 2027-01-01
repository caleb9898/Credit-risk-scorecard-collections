# Registro de decisiones

Cada entrada: contexto → decisión → consecuencias. Una decisión se puede revisar, pero el cambio y
su motivo se escriben aquí primero.

## ADR-001 — Dataset: UCI Credit Card Default (Taiwán) — *Aceptada*
Contexto: quería un dataset público y limpio para la v1 y consideré Give Me Some Credit y UCI Taiwán.
Give Me Some Credit es una sola foto, sin montos de exposición ni historial mes a mes. UCI Taiwán
tiene seis meses de estado de pago, facturas y pagos por cliente.
Decisión: usar UCI Taiwán. Permite el scorecard de PD, un proxy de EAD (factura frente a límite) y
un análisis **empírico** de roll rates a partir de las secuencias mensuales de `PAY_*`, que es la
capa de cobranza que distingue este proyecto del ejercicio habitual de scorecard.
Consecuencias: este dataset se ha analizado muchas veces, así que el valor está en el método y en la
capa de cobranza, no en el AUC principal. Ver ADR-003/004 para lo que los datos no permiten. Un
dataset más grande y desordenado (Home Credit, Lending Club) es una posible v2.

## ADR-002 — Excluir los atributos sensibles de las variables del modelo — *Aceptada*
Decisión: `SEX` y `MARRIAGE` no son entradas del modelo. Se usan solo para auditar resultados
(Fase 12). `AGE` y `EDUCATION` son variables candidatas solo con una justificación escrita (se decide
en la Fase 4 con su IV sobre la mesa) y se incluyen en la auditoría de equidad en cualquier caso.
Consecuencia: el desempeño bruto puede ser algo menor; se reporta, no se oculta.

## ADR-003 — Diseño de validación sin dimensión temporal — *Aceptada*
Decisión: hold-out estratificado 80/20 (el test se toca una sola vez) + validación cruzada
estratificada de 5 folds repetida (3 repeticiones) sobre la parte de entrenamiento, para selección y
ajuste. Una validación fuera de tiempo genuina es imposible con estos datos, y el README lo dice.
El análisis de estabilidad y deriva (Fase 11) usa **escenarios sintéticos declarados**. Un diseño de
pseudo-cosecha con ventana desplazada (variables de los meses 2–6 → mora en el mes 1) es un posible
añadido, a decidir en la Fase 11. El que se use debe etiquetarse como simulación de deriva, no como
deriva observada.

## ADR-004 — Proxy de EAD y LGD como supuestos — *Aceptada*
Decisión: proxy de EAD = max(BILL_AMT1, 0) + CCF × max(LIMIT_BAL − BILL_AMT1, 0); CCF y LGD son
grillas de escenarios en `config/assumptions.yaml`, nunca se estiman. La pérdida esperada se reporta
como función de esos supuestos (tablas y mapas de sensibilidad), y el README lo dice en palabras
simples.
Alternativa considerada: estimar la LGD con un segundo dataset que tenga recuperaciones (por ejemplo
Lending Club). Rechazada para la v1 porque mezclaría dos poblaciones y productos distintos en una
misma cifra de pérdida.

## ADR-005 — Binning WOE con `optbinning`; regresión logística como campeón — *Aceptada*
Decisión: binning WOE monótono y con restricciones mediante `optbinning`; los tests unitarios
verifican el IV contra un cálculo independiente. Campeón = regresión logística sobre variables WOE
(interpretable y compatible con un scorecard). Retador = LightGBM. El campeón se elige con criterios
documentados, no solo por AUC.

## ADR-006 — La etapa de PySpark corre en modo local — *Aceptada*
Contexto: el plan original era correr el pipeline de PySpark en Databricks. Eso añade una plataforma
externa que nadie que clone el repositorio puede reproducir, y el dataset (30,000 filas) no necesita
un clúster.
Decisión: el pipeline de variables en PySpark se desarrolla, prueba y ejecuta con una sesión local
de Spark (`local[*]`), con un test de paridad contra la implementación en pandas. El registro de
ejecución (versión de Spark, conteos de filas, resultado de la paridad) se guarda en `docs/evidence/`.
Consecuencias: todo el proyecto corre desde un clon limpio en una sola máquina. El README debe decir
con claridad que Spark corrió en modo local: esta etapa muestra que el pipeline es portable a Spark,
no muestra desempeño a escala. Correr el mismo código en un clúster administrado queda como trabajo
futuro opcional.

## ADR-007 — Datos crudos incluidos en el repositorio — *Aceptada*
Contexto: los resultados deben poder reproducirse desde un clon limpio sin un paso manual de
descarga, y el archivo es pequeño (alrededor de 5.5 MB). La licencia (CC BY 4.0) permite la
redistribución con atribución.
Decisión: subir el archivo crudo sin cambios, con su SHA-256 registrado en `docs/DATA.md`.

## ADR-008 — Tratamiento de las anomalías de los datos — *Aceptada*
Contexto: las verificaciones de calidad de datos (`notebooks/01_eda.ipynb`, cifras en
`reports/metrics/data_quality.json`) encontraron códigos que la documentación del dataset no
describe, además de saldos negativos, cuentas inactivas, filas idénticas y montos con colas largas.
Cada punto necesita una decisión antes de modelar. Cuando se tomaron estas decisiones todavía no
existía la partición train/test, así que se tomaron sin mirar tasas de default por código ni por
variable. El target se usó solo para el conteo global de defaults y para contar filas idénticas con
y sin la columna del target.

Decisiones:
- **`EDUCATION` 0, 5, 6 → 4 ("otros"); `MARRIAGE` 0 → 3 ("otros").** 345 filas (1.15%) y 54 filas
  (0.18%). La documentación no da significado a estos códigos, y "otros" es la única categoría
  documentada que no afirma ninguno. El mapeo está fijo en `creditrisk.data.clean`, no depende de
  los datos y falla ante cualquier código que no haya visto.
- **Los códigos −2 y 0 de `PAY_*` se conservan como categorías propias.** No se fusionan con −1 ni
  se colocan en la escala de meses de atraso. Su significado es un **SUPUESTO** (sin documentación y
  sin cita). La evidencia viene de mayo a agosto, emparejando el estado de un mes con el estado de
  cuenta de ese mes y el pago hecho el mes siguiente (ver ADR-009 para el porqué de este
  emparejamiento). Código 0: el 2.0% de las cuentas-mes no tiene estado de cuenta positivo y el 0.2%
  de los estados de cuenta positivos se paga completo, lo que encaja con "crédito revolvente".
  Código −2: el 63.4% no tiene estado de cuenta positivo, y el 93.5% de los positivos se paga
  completo, así que se lee como "sin saldo, o saldo cancelado", que es más amplio que el habitual
  "sin consumo".
- **El estado de septiembre (`PAY_1`) no está en el mismo plano que los meses anteriores.** El
  código 1 (un mes de atraso) aparece 3,688 veces en `PAY_1` y 28, 4, 2, 0 y 0 veces en
  `PAY_2`…`PAY_6`, mientras que el código 2 es frecuente en todos los meses. En septiembre, 1,689
  cuentas cuya factura es cero o negativa llevan un código de atraso; en los meses anteriores eso
  ocurre en 22 a 125 cuentas, y esas cuentas se codifican como −2. Una parte grande del grupo "un
  mes de atraso" de septiembre no es, por tanto, una mora que se pueda ver en las facturas. No se
  recodifica nada. La Fase 4 decide cómo tratan a `PAY_1` las variables que comparan meses, y la
  Fase 10 debe declararlo como limitación del análisis de roll rates: las transiciones hacia
  septiembre no se pueden leer como las de los otros meses.
- **Las facturas negativas y las que superan el límite se conservan.** Hay facturas negativas en 590
  a 688 cuentas por mes y facturas mayores que `LIMIT_BAL` en 798 a 2,115. El archivo no las define;
  se leen como saldos a favor y cuentas sobregiradas (interpretación). El piso en cero se aplica
  solo dentro de las fórmulas que lo necesitan (utilización, el proxy de EAD de ADR-004).
- **Las cuentas inactivas permanecen en la población.** 795 cuentas tienen todas las facturas y
  todos los pagos en cero durante los seis meses (866 tienen todas las facturas en cero). Tienen una
  línea de crédito abierta, así que un banco las puntuaría, y quitarlas cambiaría la población a la
  que se refiere todo resultado posterior. 495 de las 795 llevan un código de atraso en `PAY_1` sin
  haber tenido nunca nada facturado (la misma anomalía de arriba).
- **Las filas idénticas se conservan.** La columna `ID` del archivo crudo es un número de fila (de 1
  a 30,000) y no está documentada como clave de cliente; el cargador la descarta. Sin ella, 35 filas
  (0.12%) repiten una fila anterior en todas las columnas. 30 de ellas son cuentas inactivas, que
  por fuerza se parecen. Las otras 5 tienen facturas o pagos y pueden ser registros repetidos, pero
  nada en el archivo lo confirma, y eliminar filas por una conjetura cambiaría la población.
  Consecuencia para la Fase 3: 227 filas tienen un gemelo en las variables candidatas del modelo,
  así que los gemelos pueden caer a ambos lados de la partición train/test. La Fase 3 cuenta cuántos
  lo hacen y guarda el conteo.
- **No se elimina ni se trunca ningún valor.** Las facturas y los pagos tienen colas derechas largas,
  y no hay forma de distinguir un error de un saldo grande. Las variables en bins y los modelos de
  árboles no son sensibles al tamaño de un valor extremo. Los percentiles guardados en
  `data_quality.json` son solo descriptivos: cualquier umbral que necesite un paso posterior se
  ajusta ahí con datos de entrenamiento.

Consecuencias: el único cambio a los valores crudos es la recodificación de `EDUCATION` y
`MARRIAGE`. El significado de −2 y 0 sigue siendo un supuesto, y la Fase 10 debe mostrar cómo
cambian sus resultados con un mapeo distinto de estos códigos a tramos de mora.

## ADR-009 — Timing de pagos e información disponible al momento de predecir — *Aceptada*
Contexto: el archivo no dice qué estado de cuenta cancela un pago, a qué estado de cuenta y a qué
pago se refiere un estado de pago, ni en qué fecha se registró cada columna. La ingeniería de
variables necesita lo primero, y "ninguna variable usa información del período del target" necesita
lo otro.

Evidencia (`reports/metrics/data_quality.json`):
- Entre las cuentas que pagaron algo en un mes, el pago es igual al estado de cuenta del mes
  anterior en el 16.4% a 19.8% de los casos, y al del mismo mes en el 2.5% a 2.7%; casi todos estos
  últimos son cuentas cuyos dos estados de cuenta tienen el mismo monto.
- En todas las cuentas, las compras implícitas entre dos estados de cuenta consecutivos y el pago
  entre ellos son negativas en alrededor del 0.4% de las cuentas por mes si el pago cancela el
  estado de cuenta anterior, y en el 15.8% a 19.1% si cancela el del mismo mes.
- De mayo a agosto, emparejar el estado del mes k con el estado de cuenta k y el pago del mes
  siguiente encaja con los códigos documentados mucho mejor que emparejarlo con el pago del mismo
  mes: con el código −1 ("pagó puntualmente") el 98.4% de los estados de cuenta positivos se paga
  completo, frente al 75.8%.

Decisiones:
- `PAY_AMTk` se trata como el pago del estado de cuenta `BILL_AMT{k+1}`. Los ratios de pago se
  construyen como `PAY_AMTk / BILL_AMT{k+1}`, lo que da cinco meses utilizables.
- El modelo se puntúa a fines de septiembre de 2005 para predecir el default de octubre de 2005.
  Todas las columnas distintas del target son variables candidatas, excepto `SEX` y `MARRIAGE`
  (ADR-002). Que todas se conocieran antes de octubre es un **SUPUESTO** que descansa en la
  descripción del dataset.
- **`PAY_1` es la columna con más riesgo bajo ese supuesto.** Si siguiera la misma regla que los
  meses anteriores, se fijaría con el pago de octubre, que pertenece al período del resultado y no
  está en el archivo. Las anomalías de ADR-008 sugieren que en cambio se registró con otro criterio,
  pero el archivo no permite resolverlo. `PAY_1` sigue como variable candidata. La Fase 4 y la Fase 5
  deben ejecutar, solo con datos de entrenamiento, una verificación de fuga con nombre propio: su
  information value frente al umbral de alarma de 0.5, y el desempeño del modelo con y sin `PAY_1`,
  reportado como sensibilidad.
- `LIMIT_BAL`, `AGE` y `EDUCATION` tampoco tienen fecha en el archivo. Un límite de crédito puede
  ajustarse en respuesta al comportamiento, así que `LIMIT_BAL` podría reflejar una fecha posterior
  a septiembre. Esto no se puede verificar y se declara como limitación.

Consecuencias: si la verificación de `PAY_1` da la alarma, el tratamiento de `PAY_1` se decide de
nuevo en este registro antes de cerrar ningún modelo. Alternativa considerada: excluir `PAY_1` ahora
y modelar solo con los meses 2–6. Rechazada porque descartaría el comportamiento más reciente sin
evidencia de que haya fuga.

**Actualización (Fase 4): la verificación dio la alarma y la decisión cambia.** En train, el estado
de septiembre agrupado (`STATUS_SEP`) tiene un IV de 0.873, por encima del umbral de 0.5
(`reports/metrics/woe_iv.json`). El IV del estado de pago crece con la cercanía al resultado (abril
0.285, mayo 0.330, junio 0.353, julio 0.412, agosto 0.550), pero el salto de agosto a septiembre es
mucho mayor que los anteriores. Puede ser solo recencia o puede ser información de octubre; el
archivo no permite distinguirlo. Decisión: **el modelo campeón se construye sin `STATUS_SEP`**. El
modelo con `STATUS_SEP` se ajusta solo como sensibilidad, para mostrar cuánto ganaría la predicción
si el dato fuera legítimo, y se reporta como tal. Los montos de septiembre (`BILL_AMT1`, `PAY_AMT1`)
se siguen usando: en la Fase 2 quedó establecido qué estado de cuenta paga cada pago, y que se
conocieran antes de octubre sigue siendo el SUPUESTO de arriba. Consecuencia: el desempeño del
campeón será probablemente menor que el de los análisis públicos de este dataset, que suelen usar
el estado de septiembre (`PAY_0` en el archivo original); se reporta tal como salga.

## ADR-010 — Mecánica de la partición hold-out y de la validación cruzada — *Aceptada*
Contexto: ADR-003 fija el diseño (hold-out estratificado 80/20 y validación cruzada estratificada
de 5 folds con 3 repeticiones). Faltaba decidir cómo se crea y se guarda la partición para que el
conjunto de test sea siempre el mismo. Las cifras están en `reports/metrics/split.json`.

Decisiones:
- **La partición se crea una sola vez y se guarda en el repositorio**, en
  `data/splits/holdout_index.csv` (una línea por fila del archivo crudo: su posición y `train` o
  `test`). Regenerarla solo desde la semilla podría dar otro resultado con otra versión de las
  librerías; el archivo guardado fija el test. Además del archivo crudo, es el único archivo bajo
  `data/` que se sube al repositorio, y no contiene datos de clientes, solo posiciones.
  `make split` compara el archivo con lo que produce la semilla del proyecto y nunca lo reemplaza;
  si el archivo falta, da error en lugar de crear un test nuevo. Un test hace la misma comparación.
  Si esa comparación falla, el archivo guardado manda: se conserva y se investiga qué cambió
  (semilla, datos o versión de una librería).
- **Versiones de librerías.** Cada archivo de métricas guarda, junto al commit, la semilla y el
  hash de los datos, las versiones de Python y de las librerías que pueden cambiar un resultado
  (numpy, pandas, scipy, scikit-learn, statsmodels, optbinning y, desde la Fase 6, lightgbm y
  joblib). Las dependencias solo fijan una versión mínima; así, si un clon futuro obtiene otro
  número, se puede ver con qué versiones se produjo el original.
- **Las filas se identifican por su posición en el archivo crudo** (0 a 29,999). La columna `ID` se
  descarta al cargar (ADR-008), y la posición es estable porque el hash del archivo está fijado.
- **Se estratifica solo por el target.** Train: 24,000 filas y 5,309 defaults; test: 6,000 filas y
  1,327 defaults. La tasa de default es 22.12% en ambas partes, con una diferencia de 0.004 puntos
  porcentuales. Esto se cumple por construcción: la estratificación reparte los defaults en
  proporción. Como referencia de la precisión con que 6,000 filas estiman una tasa, el intervalo de
  Wilson del 95% para la tasa de test va de 21.1% a 23.2%.
- **Los folds de validación cruzada no se guardan en archivo, pero quedan fijados por una huella.**
  Se generan con la semilla del proyecto sobre train, en su orden original
  (`creditrisk.data.split.make_cv`). Los 15 folds de validación tienen 4,800 filas cada uno, con
  1,061 o 1,062 defaults. Su huella SHA-256 está guardada en `split.json`, y un test la compara con
  los folds que se generan hoy: si una actualización de librerías los cambiara, el test fallaría en
  vez de cambiar en silencio todos los resultados de validación cruzada.
- **Los gemelos no se mueven de lado.** 43 de las 6,000 filas de test tienen un gemelo en train en
  las variables candidatas del modelo, y 41 de esas 43 son cuentas inactivas (todas las facturas y
  pagos en cero). 42 filas de train tienen un gemelo en test, y 140 filas de train tienen un gemelo
  dentro de train, que puede caer en otro fold. Forzar que queden del mismo lado supondría que son
  el mismo cliente, cosa que el archivo no permite afirmar (ADR-008). El efecto posible es que el
  test y la validación cruzada se vean ligeramente optimistas.
- **Sensibilidad por gemelos, fijada antes de ver el test.** Cada evaluación final sobre el test se
  reporta sobre las 6,000 filas y, como sensibilidad, sobre las 5,957 filas que no tienen un gemelo
  en train. Se decide ahora para que no dependa de ningún resultado de test.
- **Acceso al test.** El código de las fases siguientes debe usar `load_train()` para todo.
  `load_test()` se reserva para la evaluación final de un modelo terminado: una vez por modelo, sin
  cambiar nada después por lo que muestre. Un test revisa el código y los notebooks y falla si un
  archivo que no está en una lista corta carga el test o el archivo completo.

Limitación: train y test vienen del mismo período (abril a septiembre de 2005, resultado en
octubre), así que el test mide el desempeño dentro de la misma foto y no hacia el futuro. No
sustituye a una validación fuera de tiempo, que estos datos no permiten (ADR-003). Además, las 43
filas de test con gemelo en train no son casos de prueba del todo independientes.

## ADR-011 — Variables candidatas, binning WOE y preselección — *Aceptada*
Contexto: la Fase 4 construye las variables, las agrupa en bins con WOE y decide cuáles pasan al
modelo. Todo se calcula con la parte de entrenamiento (24,000 filas); las cifras están en
`reports/metrics/woe_iv.json` y el análisis en `notebooks/02_woe_iv_binning.ipynb`.

Decisiones tomadas antes de calcular:
- **Variables.** 24 candidatas construidas fila por fila, sin ajustar nada a los datos
  (`creditrisk.features.engineering`): límite, edad y educación; utilización por mes (la factura
  negativa cuenta como cero), su media, su máximo y su tendencia (septiembre menos abril); ratio de
  pago `PAY_AMTk / BILL_AMT{k+1}` por mes y su media (vacío cuando no había nada que pagar);
  historial de mora de agosto a abril (meses con atraso, peor atraso, meses desde el último atraso);
  estado de septiembre y de agosto como categorías; e indicador de cuenta inactiva.
- **El historial de mora usa solo agosto a abril**, los meses con codificación consistente
  (ADR-008). Así la sensibilidad con y sin `STATUS_SEP` (ADR-009) quita toda la información del
  **estado** de septiembre y no deja parte escondida dentro de los conteos. Los montos de
  septiembre siguen en otras variables (`UTIL_1`, `UTIL_MEAN`, `UTIL_MAX`, `UTIL_TREND` y
  `PAY_RATIO_1`).
- **Códigos de estado como categorías.** −2, −1 y 0 son categorías propias, no "cero meses de
  atraso" (ADR-008). Los atrasos de 3 o más meses se agrupan en "3+": es una regla fija de negocio,
  que no mira el target, y evita que un código casi vacío (el 8 tiene muy pocos casos) se una a una
  categoría sin relación.
- **Binning.** Cortes encontrados con `optbinning` (ADR-005); cada bin tiene al menos el 5% de las
  filas, salvo el bin de valores vacíos, que no tiene mínimo. Para las variables numéricas se
  declaró, según la lógica de negocio, la dirección de la tasa de default: sube con la utilización
  y con la mora, baja con el ratio de pago, el límite y los meses desde el último atraso; la edad va
  sin restricción. La asignación a bins, el WOE y el IV se calculan en `creditrisk.features.woe`, y
  un test comprueba que ese IV coincide con el de `optbinning` en los mismos bins.
- **Preselección.** Se recorre la lista de mayor a menor IV y se conserva cada variable salvo que su
  IV sea menor que 0.02 o que su WOE tenga una correlación mayor que 0.7 con una ya conservada. Un
  VIF mayor que 5 se marca. La lista resultante es descriptiva: la Fase 5 repite binning,
  preselección y selección dentro de cada fold, porque el IV calculado una vez sobre todo train
  vio todas las filas.

Resultados y decisiones tomadas con ellos a la vista:
- **Cinco variables superan el IV de alarma de 0.5:** `STATUS_SEP` (0.873, ver ADR-009),
  `N_DELAY_MONTHS` (0.641), `MONTHS_SINCE_DELAY` (0.630), `STATUS_AUG` (0.550) y `MAX_DELAY`
  (0.531). Las cuatro últimas vienen de agosto a abril, meses anteriores a septiembre y con
  codificación consistente, así que no deberían contener información de octubre, bajo el SUPUESTO
  de ADR-009 sobre las fechas de registro. Lo apoyan el crecimiento gradual del IV mensual de abril
  a agosto y que, en los 15 folds, el IV fuera del fold de `STATUS_AUG` (0.47 a 0.62) no se cruza
  con el de `STATUS_SEP` (0.78 a 0.97). **Se conservan.** `N_DELAY_MONTHS`, `MAX_DELAY` y
  `MONTHS_SINCE_DELAY` mantienen el orden de riesgo de sus bins en los 15 folds; en las dos últimas
  eso dice poco, porque el binning les dejó solo dos bins (en `MAX_DELAY`, "algún atraso" frente a
  "ninguno", sin la severidad). El orden de `STATUS_AUG` es menos estable (correlación de rangos
  media 0.73 y mínima 0.40) porque tres de sus categorías tienen un riesgo muy parecido.
- **`AGE` y `EDUCATION` quedan fuera del modelo** (ADR-002). Su IV en train es 0.022 en ambos
  casos, en el límite inferior de lo útil. Con muestras chicas el IV fuera del fold se infla, más
  cuantos más bins hay, así que se midió cuánto daría el azar barajando el target de validación 100
  veces por fold con los mismos bins:
  - `AGE`: su IV fuera del fold (0.030 de media) es en buena parte azar (0.015 con sus 14 bins);
    solo supera al azar en 10 de 15 folds, y el orden de riesgo de sus bins no se sostiene
    (correlación de rangos media 0.66 y mínima 0.27). **Su señal no se distingue bien del azar.**
  - `EDUCATION`: con 3 bins supera al azar en los 15 folds, así que su señal es real, aunque débil
    (llega a un IV de 0.02 fuera del fold en 10 de 15 folds porque está justo en ese umbral). **Una
    señal tan débil no alcanza para justificar un atributo demográfico**, como exige ADR-002.

  Historia de la decisión: el criterio de estabilidad se precisó al ver los primeros resultados de
  train, y la línea de azar se agregó después, al revisar la fase. El responsable del proyecto
  decidió la exclusión de ambas y, con la línea de azar a la vista, confirmó la de `EDUCATION`
  corrigiendo el motivo (al principio se había registrado como "inestable"). Ambas variables se
  incluyen en la auditoría de equidad de la Fase 12.
- **`INACTIVE` no aporta información:** las cuentas inactivas son 646 de las 24,000 de train (2.7%),
  menos que el tamaño mínimo de un bin, así que la variable queda en un solo bin. Esas cuentas
  quedan incluidas, junto con otras, en los bins de "nada que pagar" de los ratios de pago.
- **`STATUS_AUG`:** el binning unió el código 1 (muy pocos casos en agosto) con el −2, que no tiene
  relación de negocio. No afecta a nada porque la variable no queda preseleccionada, pero habría que
  corregirlo antes de reutilizarla (por ejemplo en la Fase 10).
- **Lista preseleccionada (10 variables):** `N_DELAY_MONTHS`, `PAY_RATIO_1` a `PAY_RATIO_5`,
  `PAY_RATIO_MEAN`, `LIMIT_BAL`, `UTIL_6` y `UTIL_2`. `N_DELAY_MONTHS` deja fuera a `MAX_DELAY`,
  `MONTHS_SINCE_DELAY` y `STATUS_AUG` por su correlación de WOE con ella (0.920, 0.915 y 0.763). El
  VIF máximo entre las diez es 2.55. El modelo de sensibilidad de ADR-009 parte de las mismas
  candidatas más `STATUS_SEP`, y en la Fase 5 la preselección se repite dentro de cada fold.

Limitaciones:
- El IV y la preselección son descriptivos (calculados una vez con todo train).
- Las decisiones sobre `AGE` y `EDUCATION` se tomaron con los 15 folds que la Fase 5 usará para
  medir el modelo. Como solo quitaron dos variables con IV cercano a 0.02, el optimismo posible es
  mínimo, y se prefirió mantener un único esquema de folds.
- 140 filas de train tienen un gemelo en las variables candidatas (ADR-010) y pueden caer en folds
  distintos, lo que favorece un poco la estabilidad medida.
- Las medidas de estabilidad son gruesas: la correlación de rangos con pocos bins dice poco, y el
  conteo de folds con IV ≥ 0.02 es poco informativo para variables con muchos bins.
- La única variable de tendencia (utilización de septiembre menos la de abril) resultó inútil (IV
  0.002); no se probaron tendencias del ratio de pago ni de la mora.
- `LIMIT_BAL` no tiene fecha y un banco puede ajustarlo según el comportamiento (ADR-009).

## ADR-012 — Especificación, selección y validación del modelo de PD — *Aceptada*
Contexto: la Fase 5 ajusta la regresión logística sobre las variables WOE de ADR-011 y mide su
discriminación y su calibración. Las cifras de entrenamiento están en
`reports/metrics/pd_logistic_cv.json` y el análisis en `notebooks/03_pd_model_logistic.ipynb`.

Decisiones tomadas antes de ajustar:
- **Validación cruzada de todo el procedimiento.** El binning, la preselección, la selección de
  variables y la logística forman una sola cadena (`creditrisk.models.pipeline.WoeLogitModel`), que
  se vuelve a ajustar dentro de cada uno de los 15 folds de ADR-010 y se mide en las filas que ese
  fold no vio. Un test comprueba que el binning de cada fold no ve sus filas de validación (los
  pasos siguientes usan las mismas filas), y otro que las predicciones fuera de fold quedan en las
  filas correctas. El modelo final se ajusta después con todo train.
- **Selección dentro de la logística.** Con WOE = ln(no-defaults / defaults), todo coeficiente de un
  modelo de PD debe ser negativo. Se quita primero, de a una, cualquier variable con signo positivo
  (la de mayor p-valor entre ellas) y luego, de a una, la de mayor p-valor si supera 0.05.
- **Sin regularización ni recalibración.** Máxima verosimilitud simple con statsmodels, que da
  errores estándar e intervalos de confianza interpretables. La calibración se reporta tal como sale.
- **Medición.** AUC, Gini, KS y PR-AUC sobre las predicciones fuera de fold, con intervalo bootstrap
  estratificado de 1,000 remuestreos (primera repetición, semilla del proyecto), más el AUC de cada
  repetición y el rango entre folds. Calibración: Brier, calibración global (calibration-in-the-large,
  ideal 0), pendiente (ideal 1) con su intercepto, y tabla por decil. Puntos de operación: marcar el
  10%, 20% o 30% de mayor PD, o todo lo que supere la tasa de default de train o 0.5.
- **Modelo de sensibilidad (ADR-009).** El mismo procedimiento con `STATUS_SEP` agregado a las
  candidatas dentro de cada fold, no a una lista fija.
- **Mismos folds que la Fase 4.** Esos folds ya sirvieron para excluir `AGE` y `EDUCATION`
  (ADR-011); se mantienen para tener un solo esquema y se declara como limitación.
- **Uso del test.** Una sola evaluación, con los dos modelos congelados: el archivo de métricas de
  entrenamiento guarda las variables y los coeficientes de cada modelo, y
  `creditrisk.models.final_evaluation` se niega a evaluar un modelo que no coincida con ellos, o una
  segunda versión de un modelo si el test ya se usó. Es el único módulo de la librería, además de
  `creditrisk.data.split`, que carga el test, y solo puede llamarse desde este notebook (lo
  comprueba un test). Se reporta sobre las 6,000 filas y sobre las que no tienen gemelo en train
  (ADR-010), con la diferencia de AUC entre ambos modelos por bootstrap pareado en los dos casos.
  Los puntos de operación en test son los umbrales de PD fijados en train (la tasa de default, 0.5
  y los umbrales que marcaron el 10%, 20% y 30% en validación cruzada) más la captura al marcar el
  10%, 20% o 30% de las cuentas de test con mayor PD, que es una regla de capacidad. El resultado
  se guarda en `reports/metrics/pd_logistic_test.json`.

Resultados en train:
- **Campeón: 5 variables**, todas con signo negativo y p-valor menor que 0.01: `N_DELAY_MONTHS`,
  `PAY_RATIO_1`, `PAY_RATIO_MEAN`, `LIMIT_BAL` y `PAY_RATIO_4`. La logística quitó, en este orden,
  `UTIL_6`, `PAY_RATIO_5` y `UTIL_2` por signo incorrecto, y `PAY_RATIO_3` y `PAY_RATIO_2` por
  p-valor. Las dos variables de utilización solo invierten su signo una vez que el modelo conoce el
  límite y el comportamiento de pago (las demás de utilización ya habían salido por correlación con
  ellas); `PAY_RATIO_5` se invierte porque se superpone con los otros ratios del modelo.
- **Discriminación fuera de fold del campeón:** AUC 0.718 (IC 95% 0.710 a 0.725), KS 0.341
  (0.329 a 0.357), PR-AUC 0.459 (0.447 a 0.471); el AUC por fold va de 0.707 a 0.738 y en el
  propio train es 0.720, así que no hay señales de sobreajuste. El intervalo remuestrea filas con
  los modelos de cada fold fijos; el rango entre folds y entre repeticiones refleja el reajuste.
- **Calibración del campeón:** calibración global −0.001 y pendiente 0.986; la PD media predicha
  coincide con la tasa observada. Por decil, la PD sigue la tasa observada en conjunto, pero **la
  tasa observada no crece de forma ordenada en los deciles bajos**: el decil 2 tiene una tasa mayor
  que el 3 y que el 4, y el 5 una apenas mayor que el 6. La mayor diferencia está en el decil 2
  (PD 11.0% frente a 12.7% observada). El modelo separa bien a las cuentas de mayor riesgo y poco
  entre las de riesgo bajo y medio. No se cambia el modelo por ello.
- **Modelo de sensibilidad:** AUC fuera de fold 0.761 (IC 95% 0.753 a 0.768), y sí ordena todos sus
  deciles. Si el estado de septiembre fuera legítimo, esa diferencia sería lo que cuesta excluirlo;
  si no lo es, no es un costo. El intervalo pareado de la diferencia está en los resultados en test.
- **Selección entre folds:** en el campeón, `LIMIT_BAL` y `PAY_RATIO_MEAN` entran en los 15 folds y
  `N_DELAY_MONTHS` y `PAY_RATIO_1` en 14; `PAY_RATIO_2` a `PAY_RATIO_5` se reemplazan entre sí. La
  lista exacta de variables no es única, aunque el desempeño sí es estable.

Resultados en test (una sola evaluación, `reports/metrics/pd_logistic_test.json`):
- **Campeón:** AUC 0.719 (IC 95% 0.703 a 0.736), KS 0.359 (0.333 a 0.390), PR-AUC 0.474 (0.449 a
  0.502); sin las 43 filas con gemelo en train, AUC 0.721 (0.705 a 0.737). Es compatible con la
  validación cruzada (0.718): no se detecta optimismo, aunque un solo test no permite descartar uno
  menor que su incertidumbre (unos ±0.017). PD media 21.8% frente a 22.1% observada; calibración
  global 0.024 y pendiente 1.037. También en test la tasa observada no crece de forma ordenada en
  los deciles bajos y medios (el decil 3 por debajo del 2; el 6 por debajo del 4 y del 5).
- **Modelo de sensibilidad:** AUC 0.764 (0.748 a 0.779). Diferencia con el campeón 0.044 (IC 95%
  pareado 0.035 a 0.054; 0.043 sin gemelos, 0.033 a 0.053).
- **Nada se cambia por estos resultados:** el campeón sigue siendo el modelo sin el estado de
  septiembre (ADR-009).

Limitaciones: una sola foto temporal (ADR-003); los folds ya se usaron en la Fase 4, con un efecto no
cuantificado en validación cruzada (en test no se observó optimismo); 140 filas de train con gemelo
pueden caer en folds distintos (ADR-010); los errores estándar de los coeficientes no consideran que
las variables y los bins se eligieron con los mismos datos, y son algo optimistas; la calibración
depende de la tasa de default de este archivo, que no se puede leer como la de la cartera del banco
(`docs/DATA.md`); las fechas de registro de las variables son un SUPUESTO (ADR-009).

Nota (Fase 16): decisiones posteriores autorizaron otros tres notebooks a usar `final_evaluation`: el 04 para
evaluar el retador (ADR-013), el 05 para confirmar las bandas (ADR-014) y el 09 para comparar train y test sin
el default (ADR-018). El test de guarda tiene la lista completa.

## ADR-013 — Retador LightGBM y criterio de campeón — *Aceptada*
Contexto: la Fase 6 compara el campeón logístico (ADR-012) con un modelo más flexible, LightGBM, y
decide con un criterio declarado de antemano cuál es el modelo de PD del proyecto. Las cifras de
entrenamiento están en `reports/metrics/pd_gbm_cv.json`, el retador congelado en
`artifacts/final/gbm_challenger.*` y el análisis en `notebooks/04_model_comparison_gbm.ipynb`.

Decisiones tomadas antes de evaluar el retador en test:
- **Candidatas.** Las de ADR-011 (sin `STATUS_SEP`, `AGE` ni `EDUCATION`) salvo `STATUS_AUG`: 20
  variables, con sus valores originales en lugar del WOE. El campeón terminó con 5 de ellas; el
  retador puede usar las 20, así que la comparación mide el tipo de modelo junto con la forma de
  elegir variables. `STATUS_AUG` quedó fuera tras la revisión de la primera versión del retador:
  como categoría no tiene restricción de monotonía y su efecto no se podía defender (quienes pagaron
  puntualmente en agosto salían como el grupo de mayor riesgo); su parte de atraso ya está en el
  historial, y la diferencia entre −2, −1 y 0 de agosto solo la recogen en parte `INACTIVE` y los
  ratios de pago.
- **Monotonía.** Cada variable numérica conserva, como restricción del árbol, la dirección de riesgo
  declarada en ADR-011. Los clientes sin atraso de agosto a abril (`MONTHS_SINCE_DELAY` vacío) se
  codifican con 6 meses, uno más de lo que la historia puede ver, para que la restricción también
  los cubra; en la primera versión del retador esos vacíos quedaban fuera y un cliente sin atrasos
  podía tener más PD que uno con un atraso cinco meses atrás. Ambos problemas de la primera versión
  (commit c13dbfe, huella que empieza por c02dfe57) se comprobaron reajustándola solo con train; no
  se guardaron como métricas. La restricción no cubre los vacíos de
  los ratios de pago ("nada que pagar") ni `INACTIVE`, que es categórica. Una verificación sobre
  filas de train (cada variable restringida movida sobre sus percentiles 1 a 99 en 300 filas) no
  encontró ninguna fila en que la PD se moviera en la dirección contraria (con el modelo congelado,
  25 puntos entre los percentiles 1 y 99 de cada variable, en las 300 primeras filas de train).
- **Búsqueda de hiperparámetros.** 40 combinaciones al azar, con la semilla del proyecto, de una
  grilla declarada: tasa de aprendizaje 0.02, 0.05 o 0.1; número de árboles 100, 200, 400 u 800;
  hojas por árbol 4, 8, 16 o 31; mínimo de filas por hoja 50, 100, 200 o 400; fracción de filas y de
  variables por árbol 0.7, 0.85 o 1.0; regularización L2 0, 1 o 10. Se elige la de mayor AUC medio en
  los 15 folds de ADR-010. Cada ajuste usa un solo hilo y es determinista en una misma plataforma y
  versión de LightGBM.
- **Congelamiento.** El retador final se guarda como archivo (`artifacts/final/gbm_challenger.txt`
  y `.json`) la primera vez y nunca se sobrescribe; la evaluación en test carga ese archivo, nunca un
  reajuste, y verifica su huella. Así la evaluación en test no depende de la plataforma en que se
  ejecute el notebook; la importancia de variables y la verificación de monotonía también se
  calculan sobre el archivo congelado.
- **Criterio de campeón.** LightGBM reemplaza a la logística como modelo de PD solo si en test, con
  todas las filas, su AUC es mayor en al menos 0.02, con un intervalo pareado del 95% por encima de
  cero, y su calibración en test es aceptable: calibración global entre −0.1 y 0.1 (en log-odds; unos
  1.7 puntos porcentuales de PD con una tasa del 22%) y pendiente entre 0.8 y 1.2. Los tres umbrales
  son criterios de juicio de este proyecto, no estándares, y los confirmó el responsable del
  proyecto. Las filas sin gemelo en train son solo una sensibilidad. La regla está en código
  (`creditrisk.models.final_evaluation.challenger_replaces_champion`). Transparencia: cuando se fijó
  el criterio, el AUC del campeón en test (0.719, ADR-012) ya era conocido; el retador no vio el test.
- **Qué PD usa cada fase** (fijado antes de abrir el test; el responsable del proyecto delegó la
  elección en el criterio estadístico):

  | Fase | Si LightGBM cumple el criterio | Si no lo cumple |
  |---|---|---|
  | P7 scorecard | Logística (tabla de puntos auditable) | Logística |
  | P8 pérdida esperada | PD de LightGBM, con la de la logística como comparación | PD de la logística |
  | P9 interpretabilidad | SHAP para LightGBM; puntos y códigos de razón para la logística | Puntos y códigos de razón para la logística; SHAP de LightGBM como referencia |
  | P10 priorización de cobranza | PD de LightGBM, con la logística como comparación | PD de la logística |
  | P11 estabilidad y estrés | Ambos modelos | Ambos modelos |
  | P12 equidad | Ambos modelos | Ambos modelos |
  | P13 impacto de negocio | PD de LightGBM, con la logística como comparación | PD de la logística |
  | P14 app | Scorecard logístico, indicando que la PD principal del proyecto es la de LightGBM | Scorecard logístico |

  Razón: si LightGBM gana, es la PD que mejor discrimina, y en validación cruzada ordenó todos sus
  deciles. La del campeón no crece en todos los deciles (en validación cruzada y en el test de la
  Fase 5 hay inversiones entre los deciles 2 y 3 y entre el 5 y el 6). Una PD bien ordenada en todo
  el rango es preferible para la pérdida esperada por cuenta y para cortes que todavía no se han
  fijado. El scorecard sigue siendo logístico porque necesita una estructura aditiva.
- **Uso del test.** Una sola evaluación del retador congelado, sobre todas las filas y sin gemelos,
  con la diferencia de AUC y KS frente al campeón por bootstrap pareado. El campeón no se reevalúa:
  solo se recalculan sus predicciones congeladas, y se comprueba que su AUC en test coincide con el
  de la Fase 5. El resultado se guardará en `reports/metrics/pd_gbm_test.json`.

Resultados en train (retador corregido):
- **Búsqueda:** el AUC medio por fold de las 40 combinaciones va de 0.740 a 0.745 (mediana 0.744);
  las mejores quedan prácticamente empatadas, y hasta la peor (0.740 de AUC medio por fold) supera
  al mejor fold del campeón (0.738). Se eligió: tasa de aprendizaje 0.05, hasta 800 árboles (el
  ajuste final se detuvo en los que indica `frozen_n_trees` de `pd_gbm_cv.json`, porque ningún árbol
  más podía dividirse), 16 hojas, 400 filas mínimas por hoja, fracción de filas 1.0, fracción de
  variables 0.7 y regularización L2 10.
- **Discriminación fuera de fold:** AUC 0.744 (IC 95% 0.737 a 0.751), KS 0.366 (0.353 a 0.381),
  frente a 0.718 de AUC del campeón en las mismas filas. Diferencia pareada de AUC 0.026 (0.023 a
  0.030) y de KS 0.025 (0.016 a 0.033). Es algo optimista porque la búsqueda usó estos folds, y el
  intervalo no incluye la variabilidad de la búsqueda ni la del reajuste por fold.
- **Calibración:** calibración global 0.000 y pendiente 0.961; la tasa observada crece en todos los
  deciles, a diferencia del campeón.
- **Importancia por ganancia:** `MONTHS_SINCE_DELAY` (41.3%), `N_DELAY_MONTHS` (26.6%), `MAX_DELAY`
  (6.7%) y `LIMIT_BAL` (6.4%). `MONTHS_SINCE_DELAY` y `MAX_DELAY` no están en el campeón final: la
  preselección las dejó fuera por su correlación con `N_DELAY_MONTHS`. Es probable, aunque no está
  demostrado, que parte de la ventaja del retador venga de combinar recencia, número y severidad
  del atraso; la importancia por ganancia reparte de forma arbitraria el mérito entre variables
  correlacionadas. El campeón no se modifica: ya se evaluó en test.

Resultados en test (una sola evaluación, `reports/metrics/pd_gbm_test.json`):
- **Retador:** AUC 0.744 (IC 95% 0.728 a 0.759), KS 0.368 (0.345 a 0.402), PR-AUC 0.500 (0.474 a
  0.527); sin gemelos, AUC 0.743. PD media 21.8% frente a 22.1% observada; calibración global 0.024
  y pendiente 0.993. La tasa observada crece en todos los deciles salvo entre el 4 y el 5.
- **Frente al campeón** (AUC 0.719, reproducido exactamente desde la Fase 5): diferencia pareada de
  AUC 0.025 (0.017 a 0.033), y 0.022 (0.015 a 0.029) sin gemelos. La diferencia de KS, 0.010
  (−0.005 a 0.028), no es concluyente.
- **Decisión según la regla:** se cumplen las cuatro condiciones, así que **LightGBM pasa a ser el
  modelo de PD del proyecto**, con el alcance por fase de la tabla de arriba; el scorecard de la Fase
  7 sigue siendo logístico. La estimación de la mejora supera 0.02, pero su intervalo incluye valores
  menores: la ventaja es clara y su tamaño exacto no. Nada se cambió después de ver el test.

Limitaciones: búsqueda con los mismos folds que miden el resultado; una sola foto temporal (ADR-003),
y un modelo más flexible puede ser más sensible a cambios de población, cosa que aquí no se puede
medir; los árboles pueden diferir levemente entre plataformas o versiones de LightGBM (por eso se
evalúa el archivo congelado); las salvedades de datos del campeón (ADR-009, ADR-010).

## ADR-014 — Escala del scorecard y bandas de puntaje — *Aceptada*
Contexto: la Fase 7 escribe el campeón logístico congelado (ADR-012) como una tabla de puntos. El
modelo final no cambia. Las cifras están en `reports/metrics/scorecard.json`, la tabla en
`artifacts/final/scorecard_points.csv` y el análisis en `notebooks/05_scorecard_scaling.ipynb`. La PD
principal del proyecto sigue siendo la de LightGBM (ADR-013); la del scorecard es la de la logística.

Decisiones:
- **Escala: 600 puntos = odds 4:1 (PD 20%), PDO 50; más puntos = menos riesgo.** La escala es una
  convención: no cambia el orden ni la PD. Con este modelo los puntajes posibles van de 419 a 685. Un
  ancla de 50:1 quedaría fuera de ese rango (el mejor puntaje equivale a odds de unos 13:1), y un PDO
  de 20 haría mayor el error de redondeo en PD.
- **Puntos enteros, con los exactos al lado.** Los exactos reproducen la PD del modelo (diferencia
  máxima de 4e-16 en train). Los enteros la cambian 0.61 puntos porcentuales como máximo y 0.13 en
  promedio; el AUC en train pasa de 0.7202 a 0.7207, un efecto del redondeo y no una mejora (es una
  verificación; el desempeño es el de ADR-012).
- **Término constante repartido en partes iguales entre las 5 variables**, para que el puntaje sea la
  suma de cinco números.
- **Límites de los bins con precisión completa en el archivo.** Las etiquetas son redondeadas; puntuar
  con ellas podría mover de bin a algunos clientes.
- **Bandas.** Se fijan con los puntajes fuera de fold de train y una regla fija: 10 bandas iniciales de
  tamaño parecido; unir vecinas mientras la tasa de default no baje al subir el puntaje; al menos 5%
  de las cuentas por banda; y unir vecinas cuyas tasas no se distingan (p-valor mayor que 0.05). Este
  último paso se agregó al ver en train que dos bandas vecinas quedaban con tasas de 12.4% y 12.0%; se
  decidió cuando las bandas todavía no se habían mirado en test.
- **Los límites se trasladan a la tabla publicada.** Los puntajes fuera de fold evitan tasas
  optimistas, pero vienen de repetir todo el procedimiento en cada fold, y esos modelos pueden usar
  otras variables. El orden y la separación que exige la regla solo están garantizados para ellos.
- **Una sola confirmación en test**, con las bandas ya fijadas. No es un modelo nuevo, pero sí otra
  mirada al test, y no es del todo independiente: las tasas por decil del campeón en test ya se habían
  visto en la Fase 5. El código se niega a repetirla si cambian la escala, los bins, los puntos o las
  bandas, y solo puede llamarse desde el notebook 05. Cómo se lee, fijado antes de generarla:
  - la tabla principal es la de todas las filas; la de filas sin gemelo en train es una sensibilidad;
  - el criterio "bandas monótonas" de la especificación se juzga con los puntajes fuera de fold de
    train, no con el test;
  - si dos bandas se invierten en test, se publica tal cual, con el p-valor de la diferencia, y ni los
    puntos ni las bandas se cambian. El par con más riesgo es el de las bandas 4 y 5.

Resultado en train: 7 bandas, con tasas de default fuera de fold de 60.6%, 40.1%, 24.3%, 19.6%, 16.2%,
12.1% y 8.8%. Su orden está garantizado por la regla y no es un hallazgo; los p-valores son optimistas
porque usan los mismos datos que eligieron las bandas. Con la tabla publicada, en las mismas filas (aquí
el modelo sí vio a los clientes), el 10.0% de las cuentas cambia de banda, y las tasas son 61.1%, 39.5%,
24.8%, 19.3%, 17.4%, 12.0% y 7.9%: siguen ordenadas, pero las bandas 4 y 5 quedan poco separadas
(p = 0.060). La banda 6 reúne el 30.9% de las cuentas con los puntajes fuera de fold y el 33.6% con la
tabla publicada: en la zona de riesgo bajo el scorecard distingue poco.

Confirmación en test (una sola vez, `reports/metrics/scorecard_test.json`): la tasa de default baja de
banda en banda (63.3%, 40.7%, 26.8%, 19.5%, 14.6%, 12.3% y 10.1%), y también sin gemelos. Las cuatro
primeras diferencias son significativas al 5%; entre las bandas 5 y 6 (p = 0.068) y entre la 6 y la 7
(p = 0.139) no son concluyentes. La PD media de cada banda cae dentro del intervalo del 95% de su tasa
observada; sin gemelos, la excepción es la banda 5 (PD 16.3% frente a 13.5%, con intervalo de 11.5% a
15.7%). Ni los puntos ni las bandas se cambiaron por este resultado.

Limitaciones: las del campeón (ADR-012); la PD del puntaje corresponde a la tasa de default de este
archivo; las bandas describen riesgo y no son una política de decisión (Fase 13).

## ADR-015 — Pérdida esperada: escenario de referencia, población y contraste — *Aceptada*
Contexto: la Fase 8 calcula EL = PD × EAD × LGD. ADR-004 ya fijó que la EAD y la LGD son supuestos con
grillas de escenarios; faltaba elegir un escenario de referencia y sobre qué cuentas calcular. Las cifras
están en `reports/metrics/expected_loss.json` y el análisis en
`notebooks/07_ead_lgd_expected_loss.ipynb`.

Decisiones:
- **Escenario de referencia (SUPUESTO): CCF 50% y LGD 55%.** Es ilustrativo, no la mejor estimación, y
  toda cifra se muestra junto a sus supuestos. El CCF de 50% es el centro de la grilla; es más alto que
  el 10% que el enfoque estándar de Basilea III aplica a las líneas cancelables sin condiciones
  (párrafo 84) y que el 40% de otros compromisos (párrafo 82). La LGD de 55% está algo por encima del
  piso de 50% que Basilea III fija para el crédito minorista revolvente calificado (QRRE) sin
  garantía en los modelos internos (párrafo 121). Son parámetros de capital, con PD a un año y la
  definición regulatoria de default, no mediciones de esta cartera. Fuente: Comité de
  Supervisión Bancaria de Basilea (2017), *Basel III: Finalising post-crisis reforms*.
- **El resultado principal es la sensibilidad**, no una cifra.
- **Cuentas: las 24,000 de train con PD fuera de fold** (primera repetición). Cada cuenta recibe la PD de
  un modelo que no la vio, y el test no se usa.
- **PD principal: LightGBM** (ADR-013), con la logística como comparación.
- **Bandas: las 7 del scorecard publicado** (ADR-014), para repartir la EL. Ese scorecard se ajustó con
  estas mismas cuentas; por eso el contraste por banda se hace también con bandas fuera de fold.
- **Contraste con lo observado:** exposición en default predicha (suma de PD × EAD) frente a la de las
  cuentas que cayeron en default, con intervalo bootstrap. No depende de la LGD, pero sí del CCF
  supuesto, y no valida la EAD.
- **Horizonte: el default de un solo mes** (octubre de 2005). No es una pérdida a 12 meses ni una
  provisión contable.

Resultados (NT$ de 2005, default en un mes; CCF y LGD son SUPUESTOS):
- Con los supuestos de referencia (CCF 50%, LGD 55%), la EAD es de 2,630 millones y la EL de 260 millones
  (9.9% de la EAD); con la PD de la logística, 264 millones.
- Al recorrer las dos grillas (CCF 0% a 100%, LGD 40% a 85%), la EL va de 106 a 581 millones: cambia 5.5
  veces solo por los supuestos.
- La PD ponderada por exposición (18.0% con CCF 50%) es menor que la PD media por cuenta (22.1%).
- Con CCF 50%, la banda 6, de riesgo bajo, es la que más EL acumula (28.5%), por su tamaño; la banda 1
  aporta el 21.0% con el 10.2% de las cuentas. Se igualan con un CCF de 9.2%; por debajo, la banda 1 es la
  que más acumula.
- **Contraste en el total:** la razón entre exposición en default predicha y observada va de 0.98 a 1.02
  según el CCF con LightGBM, y todos los intervalos incluyen el 1. Por quintil de exposición (CCF 50%),
  también.
- **Contraste por banda (CCF 50%):** con las bandas publicadas todos los intervalos incluyen el 1. Con
  bandas fuera de fold, la banda 7 queda subestimada (0.84, de 0.74 a 0.98) y la 5 algo sobreestimada
  (1.08, de 1.01 a 1.16). Son indicios, no una prueba: se miran siete intervalos sin corregir por ello. No
  se cambia el modelo ni las bandas.
- El contraste puede ser algo optimista: los hiperparámetros se eligieron con estos mismos folds, que
  tienen además las salvedades de ADR-010 y ADR-012.

Limitaciones:
- **La fuente no define "default"** (`docs/DATA.md`), y la LGD solo tiene sentido respecto de esa
  definición. Si fuera una mora temprana, muchas cuentas se pondrían al día y la LGD adecuada podría quedar
  por debajo de la grilla. La grilla muestra sensibilidad; no acota la pérdida verdadera.
- Los mismos CCF y LGD para todas las cuentas, independientes de la PD y de la situación económica, cuando
  en una crisis pueden empeorar a la vez.
- Un solo mes, y una muestra cuya tasa de default no representa la cartera del banco.
- `LIMIT_BAL` no tiene fecha (ADR-009) y entra también en la EAD.
- En las cuentas con saldo a favor, la fórmula de ADR-004 da un crédito no usado algo mayor que el límite;
  su efecto en el total es insignificante.

## ADR-016 — Interpretabilidad: SHAP de árbol, familias y códigos de razón — *Aceptada*
Contexto: la Fase 9 explica los dos modelos finales según el reparto de ADR-013: SHAP para LightGBM, y
puntos y códigos de razón para el scorecard logístico. Las cifras están en
`reports/metrics/interpretability.json` y el análisis en `notebooks/06_shap_interpretability.ipynb`.

Decisiones:
- **SHAP de LightGBM: el TreeSHAP exacto de la propia librería** (`pred_contrib=True`), en log-odds de
  default. Sigue las ramas del árbol: su referencia son las cuentas de train que pasaron por cada rama, ya
  guardadas en los árboles, así que no hay que elegir otra muestra y el resultado es determinista. No es el
  SHAP "intervencional" ni el condicional exacto. Alternativa descartada: el SHAP intervencional con una
  muestra de referencia, que agrega una elección arbitraria y es más lento.
- **SHAP también sumado por familia de variables** (historial de mora, razón de pago, línea de crédito,
  utilización, inactividad). Con variables correlacionadas, SHAP reparte el efecto entre ellas según cuál
  usaron los árboles para cortar. La suma por familia no depende de ese reparto *dentro* de la familia; el
  reparto *entre* familias relacionadas (la utilización se calcula con la línea) sigue sin ser único, así
  que también se informa la línea y la utilización juntas.
- **Códigos de razón: puntos que faltan frente al mejor tramo de cada variable**, hasta 3 razones, solo
  variables donde el cliente pierde puntos; los empates siguen el orden del scorecard. Responden "¿por qué
  no tiene el puntaje más alto?" y no dependen de la cartera en el momento de puntuar (los mejores tramos
  sí vienen de la tabla de puntos, ajustada con train). Alternativa descartada: medir contra la media de
  train, que diría en qué está peor que el promedio. Los textos están en `config/reason_codes.yaml`;
  nombran el factor (por ejemplo, "Proporción pagada…") sin juzgarlo, y tienen un texto propio cuando el
  estado de cuenta fue cero o con saldo a favor.
- **Puntos frente a la media de train**, para enlazar los dos modelos: los puntos exactos (sin redondear)
  centrados y divididos entre −factor son exactamente el SHAP de la regresión logística, coeficiente ×
  (WoE − WoE medio).
- **Dónde difieren los modelos:** la diferencia entre los log-odds de LightGBM y de la logística,
  centrada en train, se reparte exactamente entre familias (SHAP de LightGBM menos SHAP lineal de la
  logística, por familia).
- **Datos: las 24,000 cuentas de train con los modelos finales** (LightGBM congelado y scorecard
  publicado). Las explicaciones describen el modelo; el test no se usa.
- **Concordancia con el IV:** correlación de Spearman entre el IV y la importancia media, solo
  descriptiva y sin p-valor; también sin `INACTIVE`, cuyo IV de 0 viene de un binning de un solo tramo. En
  el scorecard, con 5 variables, solo se comparan los órdenes.
- **Ejemplos elegidos por regla:** la PD de LightGBM más cercana al percentil 95, la más cercana a la
  mediana, y la cuenta con mayor desacuerdo entre el orden de LightGBM y el del scorecard (la regla
  muestra una sola dirección).

Resultados (train):
- Comprobación de aditividad: en las 24,000 cuentas, base + Σ SHAP reproduce el log-odds de LightGBM; los
  puntos centrados reproducen el SHAP lineal de la logística; y la suma por familia reproduce la
  diferencia entre los dos modelos. Los errores máximos son del orden de 1e-15. Los puntos que faltan
  suman exactamente la diferencia con el puntaje máximo (685).
- LightGBM: el historial de mora concentra el 50% del |SHAP| medio; la razón de pago, el 19%; la línea
  de crédito, el 17%; la utilización, el 10% (línea y utilización juntas, 24.5%). La variable con más
  peso es `MONTHS_SINCE_DELAY`.
- Sumando la familia del historial de mora, y frente a no tener atrasos, un atraso en agosto suma en
  promedio 1.89 log-odds, y uno en julio o junio alrededor de 0.9: cualquier atraso sube la PD, y uno en
  agosto pesa el doble.
- Spearman entre IV e importancia en LightGBM: 0.65 (0.68 sin `INACTIVE`). `LIMIT_BAL` sube en SHAP;
  `PAY_RATIO_1`, `PAY_RATIO_2` y `PAY_RATIO_MEAN` bajan.
- Scorecard: `N_DELAY_MONTHS` es la variable que más mueve el puntaje (57% de los puntos centrados), pero
  es la primera razón solo del 26% de las cuentas, porque la mayoría no tuvo atrasos. `LIMIT_BAL` es la
  primera razón más frecuente (35%): solo el 7.5% de las cuentas está en su mejor tramo. Con la media como
  referencia, la primera razón cambiaría en el 21.5% de las cuentas.
- La correlación de Spearman entre la PD de LightGBM y el riesgo del scorecard es 0.89. De la diferencia
  entre sus log-odds, la razón de pago explica el 35%, el historial de mora el 26% y la utilización el 22%.

Limitaciones: SHAP no es causal; las explicaciones son con las cuentas con que se ajustaron los modelos;
el reparto entre variables (y entre familias relacionadas) depende de cómo cortaron los árboles, de modo
que dos modelos con casi las mismas predicciones podrían repartir distinto; los códigos de razón son
ilustrativos y no se afirma que cumplan ninguna norma de notificación al cliente.

## ADR-017 — Roll rates y priorización de cobranza: tramos, tramo actual y simulación — *Aceptada*
Contexto: la Fase 10 describe cómo se mueven las cuentas entre tramos de mora y a quién contactar primero
con capacidad limitada. ADR-008 dejó dos tareas para esta fase: declarar que las transiciones hacia
septiembre no se leen como las otras, y mostrar cómo cambian los resultados con otro mapeo de los códigos
−2 y 0. Las cifras están en `reports/metrics/collections.json` y el análisis en
`notebooks/08_rollrate_collections_strategy.ipynb`.

Decisiones:
- **Cuentas: las 24,000 de train, con la PD fuera de fold** (primera repetición), como en ADR-015. Cada
  cuenta la puntúa un modelo que no la vio. PD principal: LightGBM (ADR-013); la logística, como
  comparación. El test no se usa.
- **Mapeo de códigos a tramos (SUPUESTO), en `config/assumptions.yaml`:** −2 "sin saldo", −1 "pagó
  total" y 0 "revolvente" quedan como estados propios; los códigos 1 y 2 forman "atraso 1–2", porque el
  código 1 casi no aparece antes de septiembre (como máximo 20 cuentas por mes en train, frente a más de
  2,000 con código 2); y 3 a 8 forman "atraso 3+", porque cada código suelto tiene pocas cuentas. Los
  códigos de atraso se leen como grados, no como meses exactos. Sensibilidad: juntar −2, −1 y 0 en un
  solo estado "al día". Por construcción, esa sensibilidad no puede cambiar la cura de los tramos de
  atraso ni el AUC o la captura de las reglas por tramo; solo cambia la entrada en mora y el default por
  tramo de los estados sin atraso. No se probó un mapeo alternativo del lado del atraso.
- **Tramo actual: el estado de agosto (`PAY_2`).** Es el último estado de pago que también usa el modelo
  de PD. La comparación entre tramo y PD **no es con la misma información**: la PD usa además la factura y
  el pago de septiembre. El estado de septiembre (`PAY_1`) es lo que tendría un equipo de cobranza a fines
  de septiembre, pero dio la alarma de fuga de ADR-009: aparece como sensibilidad y se lee junto a la
  comparación principal. Las cuatro transiciones de abril a agosto
  se juntan; la de agosto a septiembre se muestra aparte.
- **Incertidumbre: bootstrap que remuestrea cuentas**, no cuentas-mes, porque los meses de una cuenta no
  son independientes. Las comparaciones entre reglas son pareadas (mismas cuentas remuestreadas).
- **Reglas de prioridad comparadas:** PD sola; tramo solo (gravedad 0, 1, 2, con las cuentas del mismo
  tramo empatadas); tramo y luego PD; y azar. Los empates se toman en orden aleatorio y se informa la
  captura esperada, para no favorecer ni castigar una regla gruesa con un desempate arbitrario.
- **Matriz de segmentación:** las 7 bandas del scorecard publicado (ADR-014) aplicadas a la PD fuera de
  fold de LightGBM pasada a la escala de puntos, cruzadas con el tramo de agosto. La regla de tratamiento
  (atraso 3+ → gestión intensiva; atraso 1–2 → llamada; sin atraso, por banda: 1–2 llamada, 3–4
  recordatorio, 5–7 sin acción) es un SUPUESTO ilustrativo, declarado en `config/assumptions.yaml`, que usa
  solo información anterior a octubre.
- **Simulación (SIMULACIÓN):** el efecto del contacto es un SUPUESTO, `u`, la proporción de las cuentas
  contactadas que caerían en default y que el contacto mantiene fuera (0%, 5%, 10% y 20%), igual para
  todas. La pérdida evitada usa la EAD y la LGD de referencia de ADR-015 (CCF 50%, LGD 55%) y sus grillas.
  Un default evitado se cuenta como pérdida evitada del todo (SUPUESTO: la cuenta no cae después); si una
  proporción `r` cayera más adelante, todo beneficio se multiplica por (1 − `r`). En la configuración, la
  clave se llamaba `cure_uplift_grid` ("aumento absoluto de la probabilidad de cura"); esta fase fijó el
  significado de arriba, la renombró `contact_effect_grid` y conservó los valores.
  **No se supone un costo por contacto:** se informa el costo de equilibrio, con el que la pérdida evitada
  paga exactamente los contactos, como promedio de la campaña y para los contactos que se agregan al
  subir la capacidad. Alternativa descartada: una grilla de costos en NT$ sin ninguna base en estos datos.
  Con el mismo efecto para todas las cuentas, priorizar por PD es lo mejor por construcción.
- **README:** la especificación pide separar lo empírico de lo simulado también en el README. El README se
  escribe en la Fase 16, que debe mantener esa separación.

Resultados (train; las cifras simuladas dependen de los supuestos):
- De abril a agosto, el 29.9% de las cuentas-mes en atraso 1–2 pasa a un estado sin atraso al mes
  siguiente (intervalo de 28.9% a 31.0%) y el 6.1% empeora a 3+. En 3+ la cura es de 9.4%. La entrada en
  mora es de 1.5% desde "sin saldo", 4.1% desde "pagó total" y 6.2% desde "revolvente".
- De agosto a septiembre, el 32.1% de las cuentas "sin saldo" aparece con atraso (entre 1% y 2% en los
  meses anteriores) y la cura de atraso 1–2 cae a 10.2%: es la anomalía de septiembre de ADR-008, no un
  cambio de comportamiento que se pueda afirmar.
- Tasa de default de octubre por tramo de agosto: 55.5% en atraso 1–2 y 57.7% en 3+ (intervalos que se
  solapan; con 390 cuentas en 3+ no se puede afirmar que tenga más default); entre 15.8% y 18.2% en los
  estados sin atraso, que aportan el 62.4% de los defaults. "Sin saldo"
  (18.2%) tiene más default que "revolvente" (15.8%), con intervalos que no se solapan; el mapeo
  alternativo lo esconde. La cura de los tramos de atraso no depende del mapeo, por construcción.
- AUC: PD de LightGBM 0.744, tramo de agosto 0.646 (diferencia de 0.0986, de 0.092 a 0.105), en parte
  porque la PD usa montos de septiembre. Frente al tramo de septiembre (0.687, sensibilidad), la
  diferencia es 0.057. Dentro de las cuentas sin atraso, la PD tiene un AUC de 0.665 (de 0.655 a 0.675);
  dentro de 3+ no hay evidencia de que ordene (0.489, de 0.435 a 0.545, 390 cuentas). "Tramo y luego PD"
  queda 0.0006 por debajo de la PD sola.
- Captura de los defaults de octubre con 5%, 10%, 20% y 30% de capacidad: PD 15.4%, 28.2%, 46.7% y 58.1%;
  tramo 12.7%, 25.3%, 41.3% y 48.6%. La ventaja de la PD crece cuando se acaban las cuentas en atraso
  (14.9% de las cuentas en agosto): con 30%, 9.4 puntos más (de 8.6 a 10.4). "Tramo y luego PD" captura
  lo mismo que la PD sola salvo con 5% (0.4 puntos menos). Frente al tramo de septiembre la ventaja es
  menor: 46.7% frente a 45.6% con 20% de capacidad.
- Con la regla de tratamiento ilustrativa, la gestión intensiva y las llamadas cubren el 21.8% de las
  cuentas y el 49.1% de los defaults; el grupo sin acción, el 56.2% de las cuentas y el 29.1% de los
  defaults.
- SIMULACIÓN: priorizando por la PD, el costo de equilibrio por contacto va de NT$ 885 a NT$ 5,547 según
  `u` y la capacidad, como promedio de la campaña; con capacidad 10% y `u` = 10%, de NT$ 1,383 a NT$ 4,891
  al recorrer las grillas de CCF y LGD. Los contactos agregados valen menos: con `u` = 10%, los que se
  suman al pasar de 20% a 30% de capacidad se pagan solo si cuestan menos de NT$ 897, frente a un promedio
  de NT$ 1,770 para la campaña de 30%.

Limitaciones: el significado de los códigos es un supuesto; las transiciones hacia septiembre no son
comparables y ese estado es sospechoso de fuga; las transiciones observadas ya incluyen la cobranza del
banco y no hay datos de tratamiento, así que el efecto de un contacto no se puede estimar; el mismo efecto
para todas las cuentas, sin selección ni saturación, y un default evitado que no vuelve; la PD y el tramo
de agosto no usan la misma información; un solo mes de resultado y una definición de default que la fuente
no da; la PD fuera de fold usa hiperparámetros elegidos con estos mismos folds (ADR-015); los cortes de las
bandas se fijaron mirando el default de estas cuentas (ADR-014), así que la separación por banda puede ser
algo optimista; las celdas de la matriz de segmentación no tienen intervalos.

## ADR-018 — Estabilidad, deriva simulada, estrés de PD y política de monitoreo — *Aceptada*
Contexto: la Fase 11 pide PSI/CSI de train frente a test, escenarios de deriva con su efecto en el PSI y
el desempeño, escenarios de estrés de PD con su impacto en la EL y una política de monitoreo. ADR-003 ya
fijó que los datos no permiten una validación fuera de tiempo y que toda deriva sería simulada. Las cifras
están en `reports/metrics/stability_test.json`, `stability.json` y `stress.json`; el análisis, en
`notebooks/09_psi_monitoring.ipynb` y `notebooks/10_stress_test.ipynb`.

Decisiones:
- **PSI y CSI con un mismo índice**, con los deciles de la muestra de referencia; los valores faltantes
  son un tramo propio y las variables con pocos valores se comparan valor por valor. Umbrales: menos de
  0.10 estable, de 0.10 a 0.25 vigilar, 0.25 o más considerar redesarrollo. Las proporciones tienen un
  piso de 10⁻⁶ para que el logaritmo sea finito; por eso un valor que la referencia nunca tuvo pesa mucho
  (una proporción de 1% de esos valores suma cerca de 0.09). Este índice reemplaza al PSI escrito al
  armar el proyecto (`validation.metrics.psi`), que ningún análisis usaba, para que haya una sola
  implementación.
- **Train frente a test, sin el resultado.** Se calcula en el módulo de evaluación final, el único que
  carga el test: lee solo las variables de las cuentas de test (la columna del resultado se descarta al
  cargarlas), las puntúa con los modelos congelados y se niega a repetirse con otros modelos. Con una
  partición aleatoria debe dar casi cero: es un control del código y de la partición, no de estabilidad
  en el tiempo.
- **Evidencia temporal: CSI mes a mes** de las variables de un solo mes (utilización, razón de pago,
  factura y pago) en las mismas cuentas de train. Alternativa descartada: la pseudo-cosecha que ADR-003
  dejaba abierta (variables de los meses 2–6 para predecir la mora del mes 1), porque exigiría otro
  modelo, su target sería un código de atraso de septiembre y no el default, y esos códigos son anómalos
  (ADR-008).
- **Escenarios de deriva (SIMULACIÓN), en `config/assumptions.yaml`:**
  - de mezcla: se vuelven a muestrear cuentas reales de train para duplicar el peso de un segmento (con
    atraso en agosto; línea en o bajo el percentil 20 de `LIMIT_BAL`, que por empates en el corte es el
    25.8% de las cuentas; utilización de septiembre sobre el percentil 80); cada cuenta conserva sus
    variables y su resultado;
  - de deterioro del default, por riesgo: las variables no cambian y los odds de default de cada cuenta
    se multiplican por ×1.25, ×1.5 o ×2, tomando su PD LightGBM fuera de fold como riesgo verdadero (un
    sustituto: el riesgo verdadero no se conoce). Cada cuenta sin default pasa a default con probabilidad
    q = (m − 1)·p / (1 − p + m·p). Es el mismo tipo de deterioro que el estrés de PD de abajo;
  - de deterioro del default, al azar (contraste): todas las cuentas sin default de un segmento pasan a
    default con la misma probabilidad, lo que multiplica los odds del segmento (×1.5 en toda la cartera y
    en las cuentas sin atraso en agosto) pero no los de cada cuenta. Es ruido que ningún modelo puede
    ordenar. El segmento sin atraso en agosto se eligió como ejemplo de deterioro en cuentas que el modelo
    ve como seguras, con el valor central de la grilla; no se fijó antes de este análisis.
  Se miden con la PD fuera de fold de los dos modelos: PSI de la PD y de la banda, CSI de las variables de
  LightGBM, AUC con un intervalo bootstrap del 95% (1,000 réplicas que remuestrean cuentas, no filas) y la
  razón entre defaults observados y esperados. En los escenarios de mezcla, una cuenta que sale c veces
  aporta c²·p·(1 − p) a la varianza de los defaults, porque sus copias tienen el mismo resultado.
  Alternativa descartada: reponderar en vez de remuestrear, que exigiría un PSI ponderado.
- **Estrés de PD (SUPUESTO):** cada multiplicador de la grilla (1, 1.25, 1.5 y 2) se aplica como un mismo
  desplazamiento de los log-odds de todas las cuentas, elegido para que la PD media sea el multiplicador
  por la base; conserva el orden y deja cada PD entre 0 y 1. Alternativa descartada: multiplicar cada PD y
  recortarla en 1, que aplana a las cuentas de más riesgo. La EL se calcula con el escenario de referencia
  de ADR-015 (CCF 50%, LGD 55%) y con uno adverso combinado (CCF 100%, LGD 70%), ambos de las grillas
  existentes.
- **Política de monitoreo** (`config/project.yaml`, reglas de práctica sin cita): PSI de la PD y CSI con
  los umbrales de arriba; revisar si el AUC cae más de 0.03 frente al de desarrollo; recalibrar si la
  banda de la razón entre defaults observados y esperados (±1.96 desviaciones bajo la hipótesis de que
  las PD son correctas) no incluye el 1. Es una prueba de la PD, no un intervalo de confianza de la razón.

Resultados:
- Train frente a test: PSI de la PD de LightGBM 0.0015, de la PD logística 0.0021, de las bandas 0.0026 o
  menos; CSI máximo 0.004. Es lo esperado con una partición aleatoria.
- Mes a mes, ninguna variable llega a un CSI de 0.10; el máximo es 0.078 (razón de pago, de julio a
  agosto).
- SIMULACIÓN, mezcla: con el doble de cuentas con atraso en agosto, el PSI de la PD LightGBM llega a 0.102
  y el AUC sube a 0.775 (de 0.765 a 0.785) sin que el modelo cambie. Con el doble de línea baja, el PSI de
  la PD queda en 0.081 pero el CSI de `LIMIT_BAL` llega a 0.261. Con el doble de utilización alta, el PSI
  es 0.044 y el CSI de `UTIL_1`, 0.197. El PSI de la PD solo cruza 0.10 en 1 de los 3 escenarios; el CSI
  los detecta todos. La calibración se mantiene en los tres para los dos modelos; el caso más cercano al
  límite es la logística con el doble de atraso en agosto (1.021, banda de 0.993 a 1.050). Eso pasa porque
  los dos modelos están calibrados dentro de esos segmentos, no porque la mezcla nunca afecte la
  calibración.
- SIMULACIÓN, deterioro por riesgo: el PSI y el CSI son cero; la razón observados / esperados sube a 1.157,
  1.297 y 1.507 con los odds ×1.25, ×1.5 y ×2 (bandas que excluyen el 1), mientras el AUC de LightGBM casi
  no cambia (0.741, 0.740 y 0.733, frente a 0.744). Solo la calibración lo detecta.
- SIMULACIÓN, deterioro al azar: la razón sube a 1.346 (toda la cartera) y 1.245 (cuentas sin atraso en
  agosto) y el AUC cae a 0.684 en los dos casos, porque los defaults agregados no tienen relación con el
  riesgo.
- SIMULACIÓN, estrés: con la PD de LightGBM, la EL de referencia pasa de NT$ 260.4 millones a 331.2, 403.9 y
  555.6 millones con ×1.25, ×1.5 y ×2 (1.27, 1.55 y 2.13 veces): crece algo más que la PD media porque el
  desplazamiento hace crecer más, en proporción, a las PD bajas, que concentran exposición. El escenario
  adverso de CCF y LGD sin estrés ya es 1.84 veces la base, entre lo que mueven la EL los multiplicadores
  ×1.5 y ×2, y llega a 3.99 veces con ×2. Las bandas del estrés son la PD LightGBM pasada a la escala del
  scorecard y a los cortes de ADR-014, no los puntos del scorecard: con ×1.25, el 60.7% de las cuentas
  pasa a una banda de más riesgo, porque las bandas del medio son angostas en PD (la banda 4 va de 17.5% a
  19.8%).

Consecuencias: el monitoreo vigila población (PSI y CSI), calibración y discriminación. Los cambios de
mezcla se ven sobre todo en la población, aunque también mueven el AUC. Un deterioro del default que
conserva el orden de riesgo solo lo ve la calibración; el disparador de AUC detecta una pérdida del orden,
no un cambio de nivel. Calibración y AUC necesitan esperar a observar el resultado.

Limitaciones: no hay deriva fuera de tiempo observada; el deterioro por riesgo usa la PD LightGBM como
riesgo verdadero y el deterioro al azar es ruido, dos extremos entre los que puede quedar un deterioro
real; cada escenario usa una sola semilla; la variación mes a mes es de las mismas cuentas; los
multiplicadores de estrés y los umbrales de la política son supuestos o reglas de práctica sin cita; la
política no fija frecuencia ni muestra mínima (el PSI sale más alto en muestras chicas solo por azar), su
disparador de AUC compara estimaciones puntuales y la calibración se mide solo en toda la cartera; el
estrés mueve el nivel de la PD, no el orden; CCF y LGD fijos por escenario; un solo mes de default; la PD
fuera de fold usa hiperparámetros elegidos con estos mismos folds (ADR-015).

## ADR-019 — Auditoría de equidad y model card generada desde las métricas — *Aceptada*
Contexto: la Fase 12 pide una auditoría por sexo, tramo de edad y educación, y un borrador de model card,
sin afirmar cumplimiento normativo. ADR-002 excluyó `SEX` y `MARRIAGE` del modelo y pidió una
justificación escrita para `AGE` y `EDUCATION`, que ADR-011 dejó fuera; ADR-013 fijó que la auditoría usa
los dos modelos. Las cifras están en `reports/metrics/fairness.json`; el análisis, en
`notebooks/11_fairness_audit.ipynb`; la model card, en `reports/model_card.md`.

Decisiones:
- **Datos: PD fuera de fold de train** (24,000 cuentas, repetición 1, los dos modelos), la misma base de
  las Fases 8 a 11. Alternativa descartada: volver a leer el resultado del test con los modelos
  congelados. Describiría el modelo final, pero reabriría un test que ya se evaluó una vez por modelo y,
  por la proporción 80/20, dejaría los grupos chicos con unas 75 cuentas (estimación, no calculada).
- **Grupos:** `SEX` como viene en la fuente; `AGE` en 21–29, 30–39, 40–49 y 50 o más (el tramo de 60 o más
  es muy chico y se une al de 50; los tamaños por década están en `fairness.json`); `EDUCATION` con sus 4
  códigos (ADR-008); y también `MARRIAGE`, que la especificación no pedía pero que ADR-002 y
  `docs/DATA.md` incluyen en la auditoría.
- **Medidas por grupo:** tasa de default, PD media, AUC, razón entre defaults observados y esperados (con la
  banda ±1.96σ de ADR-018), tasa de marcado, recall y tasa de falsos positivos. El punto de operación marca
  el 20% de la cartera con mayor PD, con un umbral común a todos los grupos (las cuentas empatadas en el
  umbral también se marcan, así que la logística, con pocos valores distintos de PD, marca un poco más);
  el 10% y el 30% se reportan como sensibilidad (capacidades de ADR-012). Cada medida y su brecha frente al
  resto de las cuentas llevan un intervalo bootstrap del 95% (1,000 réplicas, el grupo y el resto
  remuestreados por separado, con la PD y el umbral fijos, así que los intervalos no incluyen la
  incertidumbre del ajuste del modelo ni del umbral). No se usan umbrales legales (por ejemplo, la regla
  de los cuatro quintos).
- **Comparaciones múltiples.** La calibración es la única prueba formal: para cada grupo se guarda el z de
  la prueba, su p-valor y el p-valor ajustado por Holm entre los 13 grupos de cada modelo. Una diferencia
  es "clara" si el p ajustado es menor que 5% y "marginal" si solo lo es sin ajustar. Las brechas de AUC,
  recall y falsos positivos se reportan como descriptivas. Alternativas descartadas: Bonferroni, más
  conservador sin ventaja aquí, y ajustar por atributo, que controla peor el error del conjunto.
- **Prueba de variables sustitutas:** AUC fuera de fold (5 folds estratificados) de un clasificador de
  gradient boosting, con valores por defecto y sin parada temprana para que el resultado no dependa de una
  partición aleatoria interna, que predice la pertenencia a cada grupo con las 20 variables de LightGBM
  (que incluyen las 5 de la logística). Se guarda también el menor y el mayor AUC de un fold. Para el
  sexo se calcula una sola vez, porque los dos grupos son complementarios.
- **Sin mitigación.** Los modelos no se cambian: corregir la calibración por grupo exigiría usar el
  atributo (el sexo y el estado civil están excluidos por ADR-002) y sería cambiar una decisión después
  de ver resultados. Se explica, con cita, que cuando las tasas de default difieren y la predicción no es
  perfecta no se puede tener a la vez una PD calibrada dentro de cada grupo y tasas de error iguales
  entre grupos (Kleinberg, Mullainathan y Raghavan, 2016, "Inherent Trade-Offs in the Fair Determination
  of Risk Scores"; Chouldechova, 2017, "Fair prediction with disparate impact", *Big Data*).
- **Model card generada desde código** (`creditrisk.governance.model_card`): una plantilla en español con
  marcadores que se llenan desde los archivos de métricas listados y la configuración. Un test comprueba
  que no queden marcadores, que varias cifras clave de desempeño y de equidad coincidan con los JSON, que
  el archivo guardado esté al día y que no haya palabras de cumplimiento. La model card lee resultados de
  test ya guardados solo para reportarlos; el test de guardia la permite de forma explícita y comprueba
  que solo el notebook 11 la use. Responsable: Caleb Samaniego.
- **Notebook:** `11_fairness_audit.ipynb`; el de la Fase 13 pasa a `12_business_impact.ipynb` para que P12 y
  P13 sigan el orden de las fases.

Resultados (PD fuera de fold, train):
- Discriminación: con LightGBM el AUC de los grupos grandes va de 0.729 (50 o más) a 0.750 (40–49), sin
  brechas cuyo intervalo excluya el cero. Con la logística, el tramo de 50 o más tiene un AUC de 0.688, con
  una brecha de −0.032 (de −0.062 a −0.005).
- Calibración con LightGBM, después de Holm: diferencias claras en casados (observados / esperados 1.077,
  z = 4.73), solteros (0.936, z = −4.26) y educación "otros" (0.393, z = −5.27; 355 cuentas, 23 defaults).
  Marginales: hombres (1.042), mujeres (0.970) y los tramos de 21–29 (0.952), 40–49 (1.059) y 50 o más
  (1.076). Con la logística quedan además claras las de hombres (1.048), 21–29 (0.945) y 50 o más
  (1.105). Los dos modelos se evalúan sobre las mismas cuentas, así que la coincidencia no es una
  confirmación independiente.
- Educación "otros" está formada sobre todo por códigos que la fuente no documenta: en las 30,000 cuentas,
  345 de las 468 que terminan en "otros" tenían los códigos 0, 5 o 6 (`data_quality.json`, ADR-008).
- Punto de operación (20%): la tasa de marcado sigue a la tasa de default; con LightGBM se marca al 15.8%
  de posgrado (tasa de default 19.4%) y al 25.1% de secundaria (24.9%), con recall de 41.6% y 52.6% y
  falsos positivos de 9.6% y 16.0%.
- Sustitutas: el AUC de predecir los grupos va de 0.540 (40–49) a 0.681 (posgrado); para el sexo es 0.607
  (de 0.594 a 0.624 entre folds).

Consecuencias: la model card resume estos hallazgos, con la clasificación clara o marginal, y dice que las
diferencias de calibración no se corrigieron. Si el modelo se usara, la calibración por grupo debería
entrar en el monitoreo junto con la calibración por banda que ADR-018 dejó pendiente.

Limitaciones: no es una evaluación de cumplimiento; los códigos de sexo y educación se usan como vienen y
la fuente no documenta su registro; muchas comparaciones (13 grupos, 5 medidas, 2 modelos), con ajuste
solo para la calibración; los intervalos fijan la PD y el umbral; en los grupos "otros" el AUC y las tasas
de error son muy inciertos; la edad y el estado civil están relacionados y sus diferencias pueden
solaparse; el mecanismo propuesto para las diferencias de calibración no se probó; la PD fuera de fold no
es exactamente el modelo congelado y usa hiperparámetros elegidos con los mismos folds (ADR-015), así que
los AUC pueden ser algo optimistas; solo se analiza cada atributo por separado, sin combinaciones.

## ADR-020 — Política de punto de corte: costos supuestos, metas de recall y capacidad — *Aceptada*
Contexto: la Fase 13 pide una política de punto de corte a partir de una grilla de ratios de costo, un
punto de operación orientado a recall y el efecto de la política en la EL y en la tasa de default, con
curvas de compensación en lugar de un único punto. ADR-013 fijó que la Fase 13 usa la PD de LightGBM, con
la logística como comparación. Las cifras están en `reports/metrics/business_impact.json` y el análisis
en `notebooks/12_business_impact.ipynb`.

Decisiones:
- **Qué decide el corte: una acción preventiva sobre cuentas vigentes** (por ejemplo, congelar la línea o
  un contacto temprano), no la aprobación de solicitudes. Las cuentas del dataset ya fueron otorgadas y no
  hay solicitudes rechazadas, así que una política de originación no se podría validar.
- **Modelo de costos (SUPUESTO; sus resultados son SIMULACIÓN).** Una falsa alarma (cuenta marcada que no
  cae en default) cuesta 1. R es el beneficio neto de actuar sobre una cuenta que caería en default frente
  a no actuar, en falsas alarmas, con la grilla 2, 5, 10 y 20 (`config/assumptions.yaml`). R incluye qué
  tan bien funciona la acción, que no se observa: si la acción no tuviera efecto, R sería 0 y no habría
  ahorro. Los costos son por cuenta, no por monto. Con una PD calibrada, el umbral de costo mínimo es
  1 / (1 + R) (umbral teórico, no se elige con los datos); además se busca el umbral de costo mínimo
  observado, que se elige y se mide en las mismas cuentas y es algo optimista.
- **Ahorro absoluto, no relativo.** El ahorro es la diferencia de costo entre la más barata de las reglas
  sin modelo (no marcar a nadie o marcar a todos) y el umbral teórico, en falsas alarmas por cada 1,000
  cuentas. Un ahorro en porcentaje dependería de dónde se ponga el cero de la escala de costos (por
  ejemplo, si una cuenta bien marcada también paga el costo de la acción): los umbrales y el ahorro
  absoluto no cambian, el porcentaje sí. Alternativa descartada: reportar el porcentaje con la matriz de
  costos completa, que agrega un supuesto más sin cambiar la decisión.
- **Capacidad y R implícito.** Para las capacidades de ADR-012 (marcar el 10%, 20% o 30% de mayor PD) se
  reporta el R para el que ese corte sería el teórico, 1 / umbral − 1, válido si la PD está calibrada. La
  curva del porcentaje marcado según R (de 1 a 30) usa el umbral teórico; el mínimo observado, que salta
  entre R vecinos porque la curva de costo es plana, se muestra como referencia.
- **Metas de recall (SUPUESTO): 50%, 60%, 70% y 80%** de los defaults. El umbral es el más alto que
  alcanza la meta, así que en train la meta se cumple por construcción.
- **Efecto en la tasa de default y en la EL, como concentración del riesgo**, comparando medidas del mismo
  tipo: la exposición en default capturada (observada, salvo por el CCF de la EAD) con el recall, y la EL en
  las cuentas marcadas (estimación con CCF 50% y LGD 55%, SUPUESTOS de ADR-015) con la proporción de la PD
  en las marcadas. Las dos se reportan para toda la grilla de CCF; con una LGD común, la proporción de EL no
  depende de la LGD. **No se calcula pérdida evitada:** requeriría un efecto de tratamiento, que la Fase 10
  trata como SIMULACIÓN (ADR-017).
- **Datos: PD fuera de fold de train** (24,000 cuentas, repetición 1). El test no se usa: fijar un umbral
  es una decisión. Los resultados de test ya guardados para los puntos de operación de ADR-012
  (`pd_gbm_test.json`) no se leen en este análisis.
- **Incertidumbre:** intervalos bootstrap del 95% (1,000 réplicas) que remuestrean cuentas con la PD fija.
  En las tablas de cada punto el umbral queda fijo. El ahorro y la diferencia de costo entre modelos usan
  el umbral teórico, que es fijo; en cada réplica se recalcula la tasa de default, y con ella la regla sin
  modelo más barata. Para el punto de costo mínimo, el R implícito y las diferencias entre modelos por
  capacidad y por meta de recall, el umbral se vuelve a elegir en cada réplica. Los dos modelos usan las
  mismas cuentas (bootstrap pareado, como pide la comparación de modelos de las normas de rigor).

Resultados (PD LightGBM fuera de fold; R, metas de recall, CCF y LGD son SUPUESTOS):
- Marcar el 20% de mayor PD captura el 46.7% de los defaults (45.4% a 48.0%); las cuentas que quedan sin
  marcar tienen una tasa de default de 14.7%, frente a 22.1% en toda la cartera.
- El umbral teórico y el de costo mínimo observado casi coinciden (0.333 frente a 0.349 con R = 2; 0.167
  frente a 0.166 con R = 5), coherente con la calibración de ADR-013 (pendiente 0.961). Con la logística y
  R = 20 los umbrales no se pueden comparar así: ninguna PD logística baja de 0.048, de modo que el umbral
  teórico marca el 100% y el intervalo del observado no puede bajar de la PD más baja (0.067); en
  porcentaje marcado, el 100% queda dentro del intervalo del observado (97.7% a 100%).
- La curva de costo es plana cerca del mínimo: con R = 5, el porcentaje marcado en el costo mínimo tiene un
  intervalo de 46.2% a 57.9%.
- Ahorro del umbral teórico frente a la mejor regla sin modelo (SIMULACIÓN), por cada 1,000 cuentas: 110.1
  falsas alarmas con R = 2 (101.4 a 119.1), 183.1 con R = 5 (165.8 a 200.5), 29.9 con R = 10 (14.3 a 46.8)
  y −1.0 con R = 20 (−5.2 a 2.4), que no se distingue de cero: con R = 20 conviene marcar el 99.7% de las
  cuentas y el modelo ya no cambia la decisión.
- Si la PD está calibrada, marcar el 20% es exactamente el corte teórico con R = 1.9 (1.8 a 2.0); el 10%,
  con R = 1.0 (0.9 a 1.0); el 30%, con R = 3.5 (3.4 a 3.6). Si actuar a tiempo vale más, el corte lo fija
  la capacidad y no el costo, y eso tiene un precio (SIMULACIÓN): con R = 5, marcar el 20% en lugar del
  47.0% que marca el umbral teórico cuesta 90.8 falsas alarmas más por 1,000 cuentas, la mitad del ahorro;
  con R = 10, marcar el 10%, el 20% o el 30% cuesta más que marcar a todos. Cerca del mínimo, en cambio, la
  curva es plana y mover un poco el corte cuesta poco.
- Llegar al 80% de los defaults exige marcar el 55.7% de las cuentas, y solo el 31.8% de las marcadas cae
  en default.
- Al 10% marcado, la exposición en default capturada va de 32.1% (CCF 0%) a 19.8% (CCF 100%), frente a un
  recall de 28.2%; desde CCF 25% queda por debajo. La EL en las marcadas frente a la proporción de PD
  (28.8%) sigue el mismo patrón. Que el riesgo esté menos concentrado en dinero que en cuentas depende del
  crédito no usado que se suponga girado.
- LightGBM frente a la logística (pareado): 1.2 puntos más de recall al 20% marcado (0.6 a 1.9); 5.3 puntos
  menos de cuentas marcadas para llegar al 80% de los defaults (3.8 a 6.7); con el umbral teórico, costo
  menor con R de 2 a 10 (con R = 5, 48.3 falsas alarmas menos por 1,000 cuentas, 36.5 a 59.3) y sin
  diferencia distinguible con R = 20. La diferencia de costo mezcla el orden de las cuentas con la
  calibración de cada modelo.

Limitaciones: R y las metas de recall son supuestos, el ahorro es SIMULACIÓN (cero si la acción no tuviera
efecto) y los costos ignoran el monto; nada de lo reportado es pérdida evitada; el costo mínimo observado
es optimista porque se elige y se mide en las mismas cuentas; los intervalos de las tablas de capacidad y
de recall fijan un umbral elegido con los datos y ninguno incluye la incertidumbre de reajustar el modelo;
la PD fuera de fold usa hiperparámetros elegidos con los mismos folds (ADR-012, ADR-013), así que el
desempeño puede ser algo optimista; los umbrales están en la escala de la PD fuera de fold y, para aplicar
una capacidad con el modelo congelado, habría que volver a fijarlos por cuantil en train; la tasa de
default de la muestra (22.1%) no representa la cartera de un banco, así que cuántas cuentas superan cada
umbral cambiaría en otra cartera; un solo mes de horizonte y una definición de default que la fuente no
documenta (`docs/DATA.md`).

## ADR-021 — App de demostración del scorecard — *Aceptada*
Contexto: la Fase 14 publica una app en Streamlit que puntúa a un cliente hipotético con el scorecard
publicado (ADR-014) y muestra su PD, puntaje, banda y códigos de razón (ADR-016). Según ADR-013, la app usa
el scorecard logístico, porque su tabla de puntos es auditable y los códigos de razón salen directamente de
ella, e indica que la PD principal del proyecto es la de LightGBM. La app está en `app/streamlit_app.py` y la lógica en `creditrisk.scoring`. No se ajusta
nada, no se leen datos y no se generan métricas nuevas.

Decisiones:
- **Entradas en los términos del extracto:** la línea de crédito, si hubo atraso (estado de 1 mes o más)
  en cada mes de abril a agosto, y los montos facturados de abril a agosto con lo pagado al mes siguiente.
  Las cinco variables se calculan con el mismo código del modelo (`payment_ratios` y
  `delinquency_history`); un test comprueba que en filas de train dan los mismos valores y el mismo puntaje
  que el pipeline. Un monto facturado de cero o negativo cae en el tramo de "sin estado de cuenta por
  pagar", igual que en el modelo. Alternativa descartada: pedir las cinco variables directamente, que es más
  corto pero menos legible y esconde ese caso.
- **La PD que se muestra es la del puntaje entero publicado**, coherente con el puntaje y la banda en
  pantalla. En train, la PD con los puntos exactos difiere como máximo 0.61 puntos porcentuales (ADR-014).
- **Banda con su tasa de default fuera de fold en train** (`bands_oof` de
  `reports/metrics/scorecard.json`), con su intervalo del 95%; son las tasas con que se fijaron las
  bandas. La banda del cliente sale de la tabla publicada, y con ella el 10.0% de las cuentas de train
  cambia de banda frente a los puntajes fuera de fold (ADR-014). Las de test no se muestran: la app no lee
  resultados del test, y el guard del test también revisa `app/`.
- **Dependencias:** en Streamlit Community Cloud se instala el paquete completo en modo editable
  (`requirements.txt`: `-e .[app]`), porque el código lee `config/`, `artifacts/final/` y
  `reports/metrics/` desde la carpeta del repositorio. Así la app corre exactamente el código del
  repositorio. Alternativa descartada: separar la puntuación en un módulo con menos dependencias, que
  instalaría más rápido pero obligaría a reorganizar código ya revisado.
- **Tres clientes de ejemplo escritos a mano** (`config/app_examples.yaml`), rotulados como hipotéticos;
  un test comprueba que ninguno repite los montos de una cuenta de train. Sirven de punto de partida y
  todos los datos se pueden editar.
- **Sin estado oculto:** el resultado depende solo de las entradas en pantalla; la única caché guarda la
  lectura de los archivos.
- **El test de la app corre en el gate:** Streamlit está en los extras `dev`, y `tests/test_app.py`
  ejecuta la app sin navegador (`streamlit.testing.v1.AppTest`) y comprueba el aviso, que cada ejemplo
  da el puntaje, la banda y la PD de `creditrisk.scoring`, y que el puntaje cambia al cambiar una entrada.
  La tabla de montos no se puede editar desde esa herramienta de test, así que el rechazo de montos
  inválidos se prueba en `creditrisk.scoring` y no en la app.

Verificación: desde un clon limpio, en un entorno virtual nuevo instalado con `requirements.txt` más
pytest (Windows, Python 3.13), pasan los tests de la app y de la puntuación, y el servidor de Streamlit
arranca y responde. Las versiones de las dependencias no están fijadas. El despliegue en Community Cloud no
se probó: al desplegar conviene elegir la versión de Python más cercana a la probada.

Limitaciones: es una demostración metodológica y no sirve para decidir créditos; la PD está en la escala
de la tasa de default de la muestra de train, no de la cartera de un banco; los valores fuera del rango de
train caen en el tramo extremo de cada variable y la app no avisa cuando un cliente es distinto de los de
train; los códigos de razón son ilustrativos y no siguen ninguna norma de notificación al cliente; muestra
el scorecard logístico, que discrimina menos que LightGBM (ADR-013).

## ADR-022 — Etapa en PySpark: variables y puntuación en lote, con paridad exacta — *Aceptada*
Contexto: la Fase 15 lleva a PySpark el pipeline de variables, con una sesión local de Spark (ADR-006).
El código está en `src/creditrisk/spark/`, los resultados en `reports/metrics/spark_parity.json` y el
registro de la ejecución en `docs/evidence/spark_local_run.json`. Se corre con
`python -m creditrisk.spark.run`.

Decisiones:
- **Todas las variables candidatas** de `build_features` (24, ADR-011), con las mismas definiciones y el
  mismo orden de columnas. Todas se calculan fila por fila sin ajustar nada, así que se pueden llevar a
  Spark sin riesgo de leakage. Alternativa descartada: solo las 5 del scorecard, que no sería un pipeline.
- **También la puntuación en lote con el scorecard publicado** (puntaje y banda), porque es un uso habitual
  de Spark en una cartera y da una comprobación fuerte: el puntaje tiene que coincidir exactamente. Como la
  tabla de puntos tiene 33 filas, se escribe en la consulta como una expresión `CASE` por variable en lugar
  de unirla con un join. El efecto es parecido a un broadcast: cada tarea recibe los puntos dentro de la
  consulta, sin shuffle ni join por rangos.
- **Solo las 24,000 cuentas de train.** Para mostrar que el código es portable no hace falta el conjunto
  de test, y el test de guarda (`tests/test_test_set_guard.py`) solo permite cargar las 30,000 filas en una
  lista corta de archivos. Spark recibe solo las columnas que usan las variables: ni el default ni los
  atributos sensibles (ADR-002).
- **Spark parte de los datos ya limpios** (ADR-008), que entrega `load_train()`. Spark no lee `.xls` de
  forma nativa, y reimplementar la limpieza duplicaría sus reglas. Los datos pasan de pandas a Spark y de
  vuelta como filas de Python con un esquema explícito: así no se depende de la conversión de PySpark con
  pandas (PySpark 4.3 avisa que todavía no soporta del todo pandas 3), y el job no guarda resultados en
  disco (en Windows, escribir con Spark exige los binarios de Hadoop, `winutils`).
- **Solo funciones nativas de Spark**, sin UDF de Python, para que Spark optimice toda la consulta. Desde
  Spark 4.0 el modo ANSI viene activado (la corrida registra `ansi_mode: true`, y se exige `pyspark>=4.0`):
  dividir por cero da error, así que las razones de pago dividen solo cuando el estado de cuenta del mes
  anterior es positivo y quedan en nulo en caso contrario, igual que el NaN de pandas.
- **Criterio de paridad, fijado en el código antes de la corrida guardada:** cada celda con el mismo tipo
  de valor (entero, decimal o texto, para que el número 1 y el texto "1" no cuenten como iguales); enteros
  y textos idénticos; los faltantes (NaN en pandas, nulo en Spark) en las mismas celdas; las columnas
  decimales con una diferencia relativa de 1e-12 como máximo, por si el orden de una suma cambia el último
  dígito; puntaje y banda idénticos. Un test comprueba además los tipos del esquema de Spark.
- **Los tests de Spark no corren en `make check`** (necesitan Java): se corren con `pytest -m spark`. La
  comparación de paridad es de pandas puro y sus tests sí corren en el gate.

Resultados (`reports/metrics/spark_parity.json`): en las 24,000 cuentas de train, las 24 variables
coinciden. Las columnas decimales son idénticas (diferencia relativa máxima de 0), así que la tolerancia no
se usó, y los faltantes caen en las mismas celdas (por ejemplo, 2,544 en `PAY_RATIO_1` y 1,125 en
`PAY_RATIO_MEAN`). Los puntajes y las bandas son idénticos en todas las cuentas. El registro de la corrida
guarda las versiones (Spark 4.3.0, Java 17, Python 3.13, Windows), el master `local[*]` y los tiempos, que
describen solo esa corrida.

Qué cambiaría a escala (sin probarlo aquí):
- Leer de un almacenamiento columnar y particionado (Parquet o Delta) en lugar de un `.xls`, y escribir el
  resultado ahí en lugar de traerlo al driver con `collect`.
- Con datos de panel reales (una fila por cuenta y mes), los meses se calcularían con funciones de ventana
  por cuenta, no con columnas anchas como las de este archivo.
- La limpieza también pasaría a Spark, con sus reglas en un solo lugar.
- Si la tabla de puntos creciera (muchas variables o tramos), se usaría un join por rangos con la tabla en
  broadcast, que seguiría siendo pequeña frente a la cartera.
- Particionar según el volumen y no fijar el número de particiones de shuffle a mano (aquí es 4 porque los
  datos son pocos).
- Revisar cada variable nueva copiada de pandas: los nulos pueden cambiar el resultado sin aviso, y el modo
  ANSI hace fallar operaciones que en pandas dan NaN o infinito.

Limitaciones: Spark corrió en modo local en una sola máquina; esto muestra que el pipeline es portable,
no su desempeño a escala. La paridad se comprobó en las cuentas de train de este archivo. La limpieza y la
partición siguen en pandas.

## ADR-023 — Documentación final, reproducibilidad y versión 1.0 — *Aceptada*
Contexto: la Fase 16 cierra el proyecto con el README, la metodología, la model card final y una prueba de
que otra persona puede obtener las mismas cifras desde un clon limpio.

Decisiones:
- **El README se genera** con `python -m creditrisk.governance.readme`: el texto está en una plantilla y
  los resultados salen de `reports/metrics/*.json` y `docs/evidence/`. Un test falla si el README quedó
  desactualizado, si la sección de resultados tiene un porcentaje o un decimal escrito a mano, o si un
  enlace relativo no existe. La alternativa, escribirlo a mano, deja las cifras expuestas a quedar viejas.
- **`docs/methodology.md` explica cómo y por qué, sin resultados.** Así cada cifra vive en un solo lugar.
- **La model card pasa a la versión 1.0** e incluye el punto de corte, la app y PySpark.
- **El generador del README lee resultados de test ya guardados**, solo para reportarlos. El test de guarda
  lo permite en ese archivo e impide que otro módulo los obtenga a través de él.
- **Prueba de reproducibilidad en clones limpios**, con un entorno nuevo en cada uno: se ejecutan todos los
  notebooks y `python -m creditrisk.governance.reproducibility` compara cada valor de
  `reports/metrics/*.json` con el publicado, sin la procedencia. Una comparación en la que los notebooks no
  volvieron a escribir ningún archivo cuenta como fallo.
- **Versiones exactas en `requirements-lock.txt`.** `pyproject.toml` sigue fijando solo versiones mínimas,
  para no impedir el uso con otras; el lock se usa como lista de restricciones (`pip install ... -c`) cuando
  se quieren las cifras exactas. Se descartó regenerar todo con las versiones nuevas: la siguiente
  actualización de una librería traería el mismo problema.
- **La versión 1.0 no depende de publicar la app.** El README dice que se probó en local.

Resultados (`docs/evidence/reproducibility_check.json`; Windows, Python 3.13):
- Con las versiones exactas, los 16 archivos que los notebooks vuelven a escribir tienen los mismos valores.
- Con las versiones más recientes al hacer la prueba, 6 de 16 son idénticos, entre ellos los cuatro de test.
  En los otros 10 cambian valores ligados al modelo logístico, al binning y a los proxies de la auditoría de
  equidad. Entre los valores de hasta 1 en valor absoluto (tasas, AUC, PSI), la mayor diferencia absoluta es
  0.0033. Algunas diferencias relativas son grandes solo porque el valor publicado es casi cero.
- Un cambio cuenta como visible si altera el tercer decimal o, en valores mayores que 1, si supera 0.1%. Hay
  5. El mayor es el PSI de la PD logística en un escenario de deriva (ADR-018), de 0.091 a 0.094, todavía
  bajo el umbral de revisión de 0.10.
- Para buscar la causa se repitió el notebook 02 cambiando una sola librería. Con optbinning 1.1.0 (en lugar
  de 1.0.0) cambia el IV medio de una variable en los folds; con numpy 2.6.0 (en lugar de 2.5.4), solo el
  último dígito de un VIF. En los demás notebooks no se aisló la causa.
- Los clones son del commit 0e01b65 (versiones exactas) y del 836c6ee (más recientes). Entre ambos, y desde
  entonces, no cambió el código que calcula métricas, solo el que genera y comprueba los documentos.

Volver a ejecutar los notebooks repite las evaluaciones en test con los mismos modelos congelados. Los
resultados fueron idénticos y no se tomó ninguna decisión a partir de ellos.

Limitaciones: la prueba no compara figuras ni salidas de los notebooks, y se hizo en una sola máquina con
Windows. El lock se comprobó solo con Python 3.13 y no se instala en versiones anteriores a 3.12.
`split.json` y `spark_parity.json` no los escriben los notebooks, así que no entran en la cuenta de 16. El
comparador también lee los resultados de test guardados, solo para compararlos.
