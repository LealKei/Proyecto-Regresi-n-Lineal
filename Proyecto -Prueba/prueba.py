import pandas as pd
import logging
from sqlalchemy import create_engine
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
import time
import streamlit as st
import sqlite3

# ==============================
# CONFIGURACIÓN
# ==============================

ruta_entrada = r'Entrada'

archivo = "Histórico_de_Tarifas_de_Energía_Eléctrica_–_EPM_(2016-2021)_20260218.csv"

meses = {
    "Enero": "01",
    "Febrero": "02",
    "Marzo": "03",
    "Abril": "04",
    "Mayo": "05",
    "Junio": "06",
    "Julio": "07",
    "Agosto": "08",
    "Septiembre": "09",
    "Octubre": "10",
    "Noviembre": "11",
    "Diciembre": "12"
}

cols = [
    'Propiedad Epm',
    'Compartido',
    'Propiedad del Cliente'
]

# ==============================
# LOGGING
# ==============================

logging.basicConfig(
    filename="etl.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ==============================
# ETL
# ==============================

def extract(url):
    logging.info("Extrayendo datos...")
    return pd.read_csv(url, dtype=str)


def transform(df):
    logging.info("Transformando datos...")

    df["Mes"] = df["Mes"].map(meses)
    df["fecha"] = pd.to_datetime(df["Año"] + "-" + df["Mes"])

    df["Rango de Consumo"] = (
        df["Rango de Consumo"].str.strip().replace({
            "Mayor CS": "Rango > CS",
            "Rango > CS": "Rango > CS",
            "0-CS": "Rango 0 - CS",
            "Rango 0 - CS": "Rango 0 - CS"
        })
    )

    df[cols] = (
        df[cols]
        .replace({r"\$": "", r"\.": "", ",": "."}, regex=True)
        .astype(float)
    )

    df = df[df["fecha"].dt.year != 2018]

    return df


def load(df, engine):
    logging.info("Cargando datos en base de datos...")
    df.to_sql("tarifas_energia", engine, if_exists="replace", index=False)


# ==============================
# MODELADO
# ==============================

def model_residencial_2025(df):

    logging.info("Iniciando modelado hasta 2025")

    df_mono = df[df["Tipo de Información"].str.lower() == "monomia"].copy()

    df_mono = df_mono[
        df_mono["Tipo de Tarifa"].isin(["Residencial", "No Residencial"])
    ]

    if df_mono.empty:
        logging.warning("No existen datos suficientes")
        return None

    df_grouped = (
        df_mono
        .groupby(
            ["Tipo de Tarifa", "Tipo de Dato", "Rango de Consumo", "fecha"]
        )[cols]
        .mean()
        .reset_index()
    )

    resultados = []

    for (tarifa, tipo_dato, rango), grupo in df_grouped.groupby(
        ["Tipo de Tarifa", "Tipo de Dato", "Rango de Consumo"]
    ):

        grupo = grupo.sort_values("fecha").reset_index(drop=True)

        if len(grupo) < 6:
            continue

        grupo["t"] = np.arange(len(grupo))

        X = grupo[["t"]]
        y = grupo[cols]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        modelo = LinearRegression()
        modelo.fit(X_train, y_train)

        y_pred_test = modelo.predict(X_test)

        epsilon = 1e-6

        error_porcentual = (
            np.abs((y_test.values - y_pred_test) /
                   np.where(y_test.values == 0, epsilon, y_test.values))
        ) * 100

        error_promedio = np.mean(error_porcentual)

        modelo.fit(X, y)

        ultima_fecha = grupo["fecha"].max()
        fecha_actual = ultima_fecha
        t_actual = len(grupo)

        while fecha_actual < pd.Timestamp("2025-12-01"):

            fecha_actual = fecha_actual + pd.DateOffset(months=1)
            periodo = fecha_actual.strftime("%Y-%m")

            pred = modelo.predict([[t_actual]])[0]

            resultados.append({
                "Tipo de Tarifa": tarifa,
                "Tipo de Dato": tipo_dato,
                "Rango de Consumo": rango,
                "Periodo_Predicho": periodo,
                "Error_Porcentual_%": round(error_promedio, 2),
                "Pred_Propiedad_Epm": pred[0],
                "Pred_Compartido": pred[1],
                "Pred_Propiedad_Cliente": pred[2]
            })

            t_actual += 1

        logging.info(
            f"Proyeccion generada hasta 2025 para "
            f"{tarifa} - {tipo_dato} - {rango}"
        )

    return pd.DataFrame(resultados)


# ==============================
# ETL COMPLETO
# ==============================

def run_etl():

    url = f"{ruta_entrada}/{archivo}"

    start_time = time.time()

    registros = 0
    predicciones = 0
    estado = "OK"

    try:
        logging.info("==== INICIO DEL PROCESO ====")

        df_raw = extract(url)
        registros_iniciales = len(df_raw)

        df = transform(df_raw)

        registros = len(df)

        engine = create_engine("sqlite:///energia.db")
        load(df, engine)

        df_pred = model_residencial_2025(df)

        if df_pred is not None and not df_pred.empty:
            predicciones = len(df_pred)

            df_pred.to_sql(
                "proyecciones_2025",
                engine,
                if_exists="replace",
                index=False
            )

        logging.info("==== PROCESO FINALIZADO EXITOSAMENTE ====")

    except Exception as e:
        estado = "ERROR"
        logging.error(f"Error general: {e}")
        registros_iniciales = 0

    end_time = time.time()
    duracion = round(end_time - start_time, 2)

    metricas = pd.DataFrame([{
        "fecha_ejecucion": pd.Timestamp.now(),
        "estado": estado,
        "duracion_segundos": duracion,
        "registros_iniciales": registros_iniciales,
        "registros_procesados": registros,
        "predicciones_generadas": predicciones
    }])

    engine = create_engine("sqlite:///energia.db")

    metricas.to_sql(
        "metricas_etl",
        engine,
        if_exists="append",
        index=False
    )


# ==============================
# DASHBOARD
# ==============================

def dashboard():

    st.title("📊 Dashboard ETL Energía")

    conn = sqlite3.connect("energia.db")

    # ======================
    # MÉTRICAS
    # ======================

    st.subheader("📈 Métricas")

    try:
        df_metrics = pd.read_sql("SELECT * FROM metricas_etl ORDER BY fecha_ejecucion DESC", conn)
        st.dataframe(df_metrics)

        if not df_metrics.empty:
            st.metric("Estado", df_metrics.iloc[0]["estado"])
            st.metric("Registros Iniciales", int(df_metrics.iloc[0]["registros_iniciales"]))
            st.metric("Registros Procesados", int(df_metrics.iloc[0]["registros_procesados"]))
            st.metric("Predicciones", int(df_metrics.iloc[0]["predicciones_generadas"]))

    except:
        st.warning("Sin métricas")

    # ======================
    # BASE ORIGINAL
    # ======================

    st.subheader("📂 Base Original (sin ETL)")

    try:
        url = f"{ruta_entrada}/{archivo}"
        df_raw = pd.read_csv(url, dtype=str)

        st.write(f"Registros originales: {len(df_raw)}")
        st.dataframe(df_raw)

    except Exception as e:
        st.warning(f"No se pudo cargar la base original: {e}")

    # ======================
    # PREDICCIONES
    # ======================

    st.subheader("🔮 Predicciones")

    try:
        df_pred = pd.read_sql("SELECT * FROM proyecciones_2025", conn)
        st.dataframe(df_pred)
    except:
        st.warning("Sin predicciones")

    # ======================
    # GRÁFICA
    # ======================

    st.subheader("📉 Evolución de Predicciones")

    try:
        df_pred = pd.read_sql("SELECT * FROM proyecciones_2025", conn)

        if not df_pred.empty:

            df_pred["Periodo_Predicho"] = pd.to_datetime(df_pred["Periodo_Predicho"])

            tarifa = st.selectbox("Tipo de Tarifa", df_pred["Tipo de Tarifa"].unique())
            tipo_dato = st.selectbox("Tipo de Dato", df_pred["Tipo de Dato"].unique())
            rango = st.selectbox("Rango de Consumo", df_pred["Rango de Consumo"].unique())

            df_filtrado = df_pred[
                (df_pred["Tipo de Tarifa"] == tarifa) &
                (df_pred["Tipo de Dato"] == tipo_dato) &
                (df_pred["Rango de Consumo"] == rango)
            ].sort_values("Periodo_Predicho")

            if not df_filtrado.empty:

                df_plot = df_filtrado.set_index("Periodo_Predicho")[[
                    "Pred_Propiedad_Epm",
                    "Pred_Compartido",
                    "Pred_Propiedad_Cliente"
                ]]

                st.line_chart(df_plot)

            else:
                st.warning("No hay datos para la selección")

    except Exception as e:
        st.warning(f"No se pudo generar la gráfica: {e}")

    # ======================
    # LOGS
    # ======================

    st.subheader("⚠️ Logs")

    try:
        with open("etl.log", "r") as f:
            st.text(f.read()[-2000:])
    except:
        st.warning("Sin logs")


# ==============================
# STREAMLIT
# ==============================

if __name__ == "__main__":

    opcion = st.sidebar.radio("Menú", ["Dashboard", "Ejecutar ETL"])

    if opcion == "Dashboard":
        dashboard()

    if opcion == "Ejecutar ETL":
        st.title("🚀 Ejecutar ETL")

        if st.button("Ejecutar"):
            with st.spinner("Procesando..."):
                run_etl()
            st.success("Proceso finalizado")
