"""Streamlit demo of the published scorecard (Phase 14, ADR-021).

The app only reads files: the scorecard in artifacts/final/, the reason-code texts and example
clients in config/, and saved metrics in reports/metrics/. All the logic is in
``creditrisk.scoring``; this file is the interface. Reader-facing text is in Spanish.

Run it from the repository root:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from creditrisk import scoring

# Statement months (most recent first) and the month of the payment that pays each one.
STATEMENT_MONTHS = ["Agosto", "Julio", "Junio", "Mayo", "Abril"]
PAYMENT_MONTHS = ["Septiembre", "Agosto", "Julio", "Junio", "Mayo"]
LABELS = {
    "N_DELAY_MONTHS": "Meses con atraso (abril a agosto)",
    "PAY_RATIO_1": "Proporción pagada en septiembre del estado de agosto",
    "PAY_RATIO_MEAN": "Proporción pagada promedio (mayo a septiembre)",
    "LIMIT_BAL": "Línea de crédito (NT$)",
    "PAY_RATIO_4": "Proporción pagada en junio del estado de mayo",
}


@st.cache_data
def card() -> scoring.Card:
    # Reading files only: the cache holds no state that depends on the user.
    return scoring.load_card()


@st.cache_data
def examples() -> dict[str, dict]:
    return scoring.load_examples()


def show_value(name: str, value: float) -> str:
    if name == "LIMIT_BAL":
        return f"{value:,.0f}"
    if name == "N_DELAY_MONTHS":
        return f"{value:.0f}"
    if math.isnan(value):
        return "Sin estado de cuenta por pagar"
    return f"{value:.1%}"


st.set_page_config(page_title="Scorecard de riesgo crediticio", layout="wide")
st.title("Scorecard de riesgo crediticio: demostración")
st.warning(
    "**Demostración metodológica.** El scorecard se ajustó con un dataset público de tarjetas de "
    "crédito de Taiwán (2005). No sirve para decidir créditos reales: la PD está en la escala de "
    "la tasa de default de esa muestra, no de la cartera de un banco, y los códigos de razón son "
    "ilustrativos y no siguen ninguna norma de notificación al cliente."
)

sc = card()
labels = {e["label"]: key for key, e in examples().items()}
choice = st.selectbox(
    "Cliente de partida (todos son hipotéticos; los datos se pueden editar abajo)", list(labels)
)
key = labels[choice]
start = examples()[key]["client"]

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Datos del cliente")
    # Widget keys include the example, so picking another example resets the inputs to it.
    limit = st.number_input(
        "Línea de crédito (NT$)",
        min_value=1,
        value=int(start["limit"]),
        step=10_000,
        key=f"limit_{key}",
    )
    st.markdown("**¿Pagó con atraso?** (estado de pago de 1 mes o más)")
    checks = st.columns(len(STATEMENT_MONTHS))
    delayed = [
        col.checkbox(month, value=bool(d), key=f"delay_{key}_{month}")
        for col, month, d in zip(checks, STATEMENT_MONTHS, start["delayed"], strict=True)
    ]
    st.markdown(
        "**Estados de cuenta y pagos** (NT$). Un monto facturado de cero o negativo "
        "(saldo a favor) significa que no había nada que pagar ese mes."
    )
    amounts = st.data_editor(
        pd.DataFrame(
            {
                "Estado de cuenta de": STATEMENT_MONTHS,
                "Monto facturado": start["bills"],
                "Pagado en": PAYMENT_MONTHS,
                "Monto pagado": start["payments"],
            }
        ),
        disabled=["Estado de cuenta de", "Pagado en"],
        hide_index=True,
        num_rows="fixed",
        key=f"amounts_{key}",
    )

with right:
    st.subheader("Resultado")
    try:
        frame = scoring.client_frame(
            limit=limit,
            delayed=delayed,
            bills=amounts["Monto facturado"].tolist(),
            payments=amounts["Monto pagado"].tolist(),
        )
    except ValueError:
        st.error(
            "Revisa los datos: los montos deben ser números y los pagos no pueden ser negativos."
        )
        st.stop()
    features = scoring.client_features(frame)
    result = scoring.score_client(features, sc)
    band = sc.band_rates[result.band - 1]

    a, b, c = st.columns(3)
    a.metric("Puntaje", f"{result.score}", help="Más puntos = menos riesgo.")
    b.metric(
        "PD del puntaje",
        f"{result.pd:.1%}",
        help="Probabilidad de default el mes siguiente (octubre de 2005 en los datos).",
    )
    c.metric(f"Banda (de {len(sc.band_rates)})", f"{result.band}", help="1 = mayor riesgo.")
    st.caption(
        f"En train, las cuentas de la banda {result.band} tuvieron una tasa de default de "
        f"{band['default_rate']:.1%} (IC 95%: {band['default_rate_low']:.1%} a "
        f"{band['default_rate_high']:.1%}), con puntajes fuera de fold. La tasa de default de la "
        f"muestra de train es {sc.train_default_rate:.1%}: la PD está en esa escala."
    )

    st.markdown("**Códigos de razón** (dónde pierde más puntos frente al mejor tramo)")
    if result.reasons:
        for k, reason in enumerate(result.reasons, start=1):
            st.markdown(f"{k}. {reason.text}: {reason.points_missing} puntos menos.")
    else:
        st.markdown("Ninguno: el cliente está en el mejor tramo de cada variable.")

    st.markdown("**Puntos por variable**")
    st.dataframe(
        pd.DataFrame(
            {
                "Variable": [LABELS[n] for n in sc.features],
                "Valor": [show_value(n, features.iloc[0][n]) for n in sc.features],
                "Puntos": result.points[sc.features].to_numpy(),
                "Puntos perdidos frente al mejor tramo": result.shortfall[sc.features].to_numpy(),
            }
        ),
        hide_index=True,
    )

base_pd = float(sc.scaling.pd_from_score(sc.scaling.base_score))
with st.expander("Cómo leer este resultado"):
    st.markdown(
        f"""
- El puntaje es la suma de los puntos de cinco variables, tomados de la tabla publicada del
  scorecard logístico. En la escala, {sc.scaling.base_score:.0f} puntos equivalen a odds de
  {sc.scaling.base_odds:.0f} a 1 a favor de no caer en default (PD de {base_pd:.0%}), y cada
  {sc.scaling.pdo:.0f} puntos más duplican esas odds.
- La PD que se muestra es la del puntaje entero. Con los puntos sin redondear, la PD del modelo
  puede diferir algunas décimas de punto porcentual.
- En las proporciones pagadas, el mejor tramo es pagar más de lo facturado: un cliente que paga
  exactamente el total también pierde algunos puntos ahí.
- Las bandas se fijaron con puntajes fuera de fold de train: cada cuenta se puntuó con un modelo
  ajustado sin ella. La tasa de cada banda es la observada en esas cuentas.
- Los valores fuera del rango de train caen en el tramo extremo de cada variable: el scorecard no
  extrapola, pero tampoco avisa cuando un cliente es distinto de los de train.
- La PD principal del proyecto es la de LightGBM, que discrimina mejor. Esta demostración usa el
  scorecard logístico porque su tabla de puntos es auditable y los códigos de razón salen
  directamente de ella.
"""
    )
