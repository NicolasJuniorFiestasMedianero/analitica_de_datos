"""
PA2 - Analítica de Datos (GRUPO 04) · App web
Alerta temprana de ítems desiertos en las contrataciones del Gobierno Regional de Lambayeque.

Funciona sin servidores de base de datos: lee el modelo (models/), las métricas (metricas.json)
y el Data Warehouse embebido (data/dw/dw_gore.sqlite) que viajan en el repositorio.

Ejecutar:  streamlit run app/app.py
"""
import json
import sqlite3
import sys
import warnings
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import DATASET, MODELOS, PREDICTORES, TARGET
from variables import PALANCAS, construir_registro

DW = RAIZ / "data" / "dw" / "dw_gore.sqlite"
AZUL, GRIS, NARANJA = "#2a78d6", "#b4b2a9", "#eb6834"
ESTADO = {"Bajo": ("#1baf7a", "✅"), "Medio": ("#eda100", "⚠️"), "Alto": ("#e34948", "⛔")}

st.set_page_config(page_title="Alerta de ítems desiertos · GORE Lambayeque", page_icon="📊", layout="wide")


# ------------------------------------------------------------------ carga (cacheada)
@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELOS / "modelo_final.joblib")


@st.cache_data
def cargar_metricas():
    return json.loads((MODELOS / "metricas.json").read_text(encoding="utf-8"))


@st.cache_data
def cargar_dataset():
    return pd.read_csv(DATASET, parse_dates=["fecha_convocatoria"])


@st.cache_data
def consultar_dw(sql: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{DW}?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con)


modelo, met, df = cargar_modelo(), cargar_metricas(), cargar_dataset()
UMBRAL = met["umbral_f1"]
OPC = met["opciones_categoricas"]
TASAS = met["tasas_por_categoria"]


def nivel(p: float) -> str:
    return "Alto" if p >= 0.5 else ("Medio" if p >= UMBRAL else "Bajo")


def prob(X: pd.DataFrame) -> np.ndarray:
    return modelo.predict_proba(X[PREDICTORES])[:, 1]


# ------------------------------------------------------------------ encabezado
st.title("Alerta temprana de ítems desiertos")
st.caption(f"Gobierno Regional de Lambayeque · SEACE {met['periodo']} · {met['n_registros']:,} ítems · "
           f"modelo: {met['modelo_seleccionado']} · Analítica de Datos USS 2026-II · Grupo 04")

c1, c2, c3, c4 = st.columns(4)
sel = next(r for r in met["comparacion"] if r["modelo"] == met["modelo_seleccionado"])
c1.metric("Ítems desiertos, nulos o cancelados", f"{met['tasa_desierto']:.1%}")
c2.metric("AUC del modelo (prueba)", f"{sel['auc']:.3f}", help="Validación cruzada 5 pliegues: "
          f"{sel['auc_cv_media']:.3f} ± {sel['auc_cv_std']:.3f}")
c3.metric("Umbral de alerta", f"{UMBRAL:.0%}", help="Maximiza F1 de la clase 'desierto'")
c4.metric("Desiertos detectados con el umbral", f"{met['umbral_metricas']['recall']:.0%}",
          help=f"Con el umbral estándar de 50 % se detectaría solo el {sel['recall']:.0%}")

tab_pred, tab_sim, tab_mod, tab_dw = st.tabs(
    ["🔎 Evaluar un ítem", "🧪 Simulador de cartera", "📈 Desempeño del modelo", "🗄️ Datos (DW embebido)"])

# ================================================================== 1. PREDICCIÓN
with tab_pred:
    st.subheader("¿Qué tan probable es que este ítem quede desierto?")
    st.write("Complete los datos que el área usuaria conoce **antes de publicar la convocatoria**.")
    with st.form("form_item"):
        a, b, c = st.columns(3)
        entidad = a.selectbox("Unidad ejecutora", OPC["entidad"], index=OPC["entidad"].index("Sede Central"))
        modalidad = b.selectbox("Procedimiento de selección", OPC["modalidad"],
                                index=OPC["modalidad"].index("Adjudicación Simplificada"))
        objeto = c.selectbox("Objeto", OPC["objeto"])
        segmento = a.selectbox("Segmento CUBSO", OPC["segmento"])
        unidad = b.selectbox("Unidad de medida", OPC["unidad_medida"], index=OPC["unidad_medida"].index("Unidad"))
        n_conv = c.number_input("N.° de convocatoria (1 = primera)", 1, 5, 1)
        valor_item = a.number_input("Valor estimado del ítem (S/)", 1_000.0, 500_000_000.0, 180_000.0, step=10_000.0, format="%.0f")
        valor_proc = b.number_input("Valor estimado del proceso (S/)", 1_000.0, 500_000_000.0, 180_000.0,
                                    step=10_000.0, format="%.0f", help="Suma de todos los ítems del proceso")
        cantidad = c.number_input("Cantidad", 1.0, 10_000_000.0, 1.0, format="%.0f")
        n_items = a.number_input("N.° de ítems del proceso", 1, 30, 1)
        posicion = b.number_input("Posición del ítem en el proceso", 1, 30, 1)
        fecha = c.date_input("Fecha prevista de convocatoria", date(2026, 3, 16),
                             min_value=date(2018, 1, 1), max_value=date(2027, 12, 31))
        sin_cons = a.checkbox("Sin periodo de consultas registrado")
        dias = b.number_input("Días del periodo de consultas", 1, 60, 3, disabled=sin_cons)
        marco = c.checkbox("Régimen especial (DU, ley especial, homologación)")
        proyecto = a.checkbox("Financiado con proyecto de inversión")
        enviado = st.form_submit_button("Evaluar riesgo", type="primary")

    if valor_proc < valor_item:
        st.info("El valor del proceso no puede ser menor que el del ítem: se usa el valor del ítem.")
    X = construir_registro(entidad=entidad, modalidad=modalidad, objeto=objeto, segmento=segmento,
                           unidad_medida=unidad, marco_especial=marco, n_convocatoria=n_conv,
                           valor_item=valor_item, valor_proceso=valor_proc, cantidad=cantidad,
                           n_items_proceso=n_items, posicion_item=posicion, fecha=fecha,
                           dias_consultas=None if sin_cons else dias, con_proyecto_inversion=proyecto)
    p = float(prob(X)[0])
    niv = nivel(p)
    color, icono = ESTADO[niv]

    r1, r2 = st.columns([1, 2])
    with r1:
        st.markdown(f"<div style='border-left:6px solid {color};padding:0.6rem 1rem;border-radius:4px;"
                    f"background:rgba(127,127,127,0.06)'><div style='font-size:0.9rem;opacity:0.75'>"
                    f"Probabilidad de quedar desierto</div><div style='font-size:2.6rem;font-weight:700'>"
                    f"{p:.1%}</div><div style='font-size:1.1rem'>{icono} Riesgo <b>{niv}</b></div></div>",
                    unsafe_allow_html=True)
        st.caption(f"Promedio histórico del GORE: {met['tasa_desierto']:.0%}. Alerta desde {UMBRAL:.0%}; "
                   "riesgo alto desde 50 %.")
        if fecha.year > 2025:
            st.caption("Para fechas posteriores a 2025 el modelo usa el patrón del último año observado.")
    with r2:
        st.markdown("**Cómo se compara con su grupo histórico**")
        comp = pd.DataFrame([
            {"Grupo": f"Procedimiento: {modalidad}", "Tasa": TASAS["modalidad"][modalidad]["mean"],
             "n": TASAS["modalidad"][modalidad]["size"]},
            {"Grupo": f"Unidad: {entidad}", "Tasa": TASAS["entidad"][entidad]["mean"],
             "n": TASAS["entidad"][entidad]["size"]},
            {"Grupo": f"Objeto: {objeto}", "Tasa": TASAS["objeto"][objeto]["mean"], "n": TASAS["objeto"][objeto]["size"]},
            {"Grupo": f"Convocatoria n.° {n_conv}", "Tasa": TASAS["n_convocatoria"][str(n_conv)]["mean"],
             "n": TASAS["n_convocatoria"][str(n_conv)]["size"]},
        ])
        barras = alt.Chart(comp).mark_bar(color=AZUL, cornerRadiusEnd=4, height=22).encode(
            x=alt.X("Tasa:Q", axis=alt.Axis(format="%", title="Tasa histórica de desiertos"),
                    scale=alt.Scale(domain=[0, max(0.8, comp.Tasa.max())])),
            y=alt.Y("Grupo:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=["Grupo", alt.Tooltip("Tasa:Q", format=".1%"), alt.Tooltip("n:Q", title="Ítems")])
        regla = alt.Chart(pd.DataFrame({"x": [met["tasa_desierto"]]})).mark_rule(
            color=GRIS, strokeDash=[4, 3], strokeWidth=2).encode(x="x:Q")
        st.altair_chart((barras + regla).properties(height=190), width="stretch")
        st.caption("Línea punteada: promedio del GORE.")

    # ---------------- prescripción: palancas cuantificadas con el modelo + acciones por factor
    st.markdown("### Acciones recomendadas")
    filas = []
    for nombre, (f, elegible) in PALANCAS.items():
        if bool(elegible(X).iloc[0]):
            p2 = float(prob(f(X))[0])
            if p2 < p - 0.005:
                filas.append({"Acción": nombre, "Probabilidad con la acción": p2, "Reducción (puntos)": 100 * (p - p2)})
    if filas:
        st.markdown("**Cambios de diseño del proceso (efecto estimado por el modelo):**")
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch", column_config={
            "Probabilidad con la acción": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Reducción (puntos)": st.column_config.NumberColumn(format="%.1f")})

    acciones = []
    if n_conv > 1:
        acciones.append("**Reconvocatoria:** antes de volver a convocar, revisar en el acta por qué quedó desierto "
                        "(requisitos de calificación, valor estimado, plazos) y corregir las bases. "
                        f"Históricamente la 2.ª convocatoria queda desierta el {TASAS['n_convocatoria']['2']['mean']:.0%} de las veces.")
    if TASAS["modalidad"][modalidad]["mean"] > met["tasa_desierto"]:
        acciones.append(f"**{modalidad}:** ampliar la indagación de mercado (al menos 3 cotizaciones) y confirmar "
                        "que existe pluralidad de proveedores antes de publicar.")
    if X.log_valor_proceso.iloc[0] > np.log10(df.valor_proceso.quantile(0.75)):
        acciones.append("**Valor alto:** validar el valor estimado con precios recientes de SEACE / Perú Compras; un "
                        "valor desactualizado es causa frecuente de propuestas que superan el monto.")
    if objeto == "Obras":
        acciones.append("**Obras:** publicar el expediente técnico completo y absolver consultas con detalle; "
                        "evitar experiencia del postor más exigente que la del mercado regional.")
    if TASAS["entidad"][entidad]["mean"] > met["tasa_desierto"] + 0.05:
        acciones.append(f"**{entidad}:** unidad con tasa histórica alta; revisión previa de bases por la Oficina "
                        "de Abastecimiento de la Sede.")
    if niv != "Bajo":
        acciones.append("**Seguimiento:** registrar el ítem en la lista de alerta y revisar participantes "
                        "registrados a mitad del plazo; si hay menos de 2, difundir la convocatoria.")
    for a_ in acciones:
        st.markdown(f"- {a_}")
    if not filas and not acciones:
        st.success("Sin factores de riesgo destacados: mantener el procedimiento estándar.")
    st.caption("Los efectos son asociaciones aprendidas de 2018-2025, no relaciones causales comprobadas: "
               "conviene validarlos con un piloto antes de adoptarlos como norma.")

# ================================================================== 2. SIMULADOR
with tab_sim:
    st.subheader("Simulador de cartera: ¿cuántos desiertos se evitarían?")
    st.write("Aplica una política a los ítems históricos y estima con el modelo los desiertos esperados "
             "antes y después (suma de probabilidades).")
    s1, s2, s3 = st.columns(3)
    anios = s1.slider("Periodo", 2018, 2025, (2024, 2025))
    elegidas = s2.multiselect("Políticas", list(PALANCAS), default=list(PALANCAS)[:1], placeholder="Elija una o más")
    adopcion = s3.slider("Adopción de la política (% de ítems elegibles)", 0, 100, 100, step=10)

    base = df[df.anio.between(*anios)].reset_index(drop=True)
    Xb = base[PREDICTORES].copy()
    p0 = prob(Xb)
    Xs = Xb.copy()
    rng = np.random.default_rng(42)
    for nombre in elegidas:
        f, elegible = PALANCAS[nombre]
        m = elegible(Xs).to_numpy() & (rng.random(len(Xs)) < adopcion / 100)
        if m.any():
            Xs.loc[m] = f(Xs.loc[m])
    p1 = prob(Xs)

    evitados = (p0 - p1).sum()
    valor = ((p0 - p1) * base.valor_item.fillna(0)).sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ítems del periodo", f"{len(base):,}")
    k2.metric("Desiertos esperados", f"{p0.sum():.0f} → {p1.sum():.0f}", f"{-evitados:.0f}", delta_color="inverse")
    k3.metric("Tasa esperada", f"{p0.mean():.1%} → {p1.mean():.1%}",
              f"{100 * (p1.mean() - p0.mean()):.1f} pp", delta_color="inverse")
    k4.metric("Valor que no se reprogramaría", f"S/ {valor / 1e6:,.1f} M",
              help="Σ (reducción de probabilidad × valor estimado del ítem)")
    st.caption(f"Desiertos reales en el periodo: {int(base[TARGET].sum())}. "
               "La simulación reutiliza el modelo final; es una estimación de impacto, no una garantía.")

    por_anio = pd.concat([
        pd.DataFrame({"Año": base.anio, "Escenario": "Actual", "p": p0}),
        pd.DataFrame({"Año": base.anio, "Escenario": "Con la política", "p": p1}),
    ]).groupby(["Año", "Escenario"], as_index=False).p.sum()
    graf = alt.Chart(por_anio).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Año:O", title=None), xOffset="Escenario:N",
        y=alt.Y("p:Q", title="Desiertos esperados"),
        color=alt.Color("Escenario:N", scale=alt.Scale(range=[GRIS, AZUL]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Año", "Escenario", alt.Tooltip("p:Q", format=".0f", title="Desiertos esperados")])
    st.altair_chart(graf.properties(height=300), width="stretch")

    st.markdown("**Ítems priorizados para revisión previa** (probabilidad ≥ umbral, con la política aplicada)")
    alerta = base.assign(prob=p1).query("prob >= @UMBRAL").sort_values("prob", ascending=False)
    st.write(f"{len(alerta):,} ítems ({len(alerta) / max(len(base), 1):.0%} de la cartera) concentran el "
             f"{alerta[TARGET].sum() / max(base[TARGET].sum(), 1):.0%} de los desiertos reales.")
    st.dataframe(alerta[["codigo_proceso", "descripcion_item", "entidad", "modalidad", "valor_item", "prob"]].head(200),
                 hide_index=True, width="stretch", column_config={
                     "codigo_proceso": "Proceso", "descripcion_item": "Ítem", "entidad": "Unidad ejecutora",
                     "modalidad": "Procedimiento",
                     "valor_item": st.column_config.NumberColumn("Valor (S/)", format="localized"),
                     "prob": st.column_config.ProgressColumn("Probabilidad", format="percent", min_value=0, max_value=1)})

# ================================================================== 3. MODELO
with tab_mod:
    st.subheader("Comparación de 6 algoritmos de clasificación")
    tabla = pd.DataFrame(met["comparacion"])[["modelo", "accuracy", "precision", "recall", "f1", "auc",
                                              "auc_cv_media", "auc_cv_std", "auc_temporal_2024_25", "ms_prediccion"]]
    tabla.columns = ["Modelo", "Exactitud", "Precisión", "Sensibilidad", "F1", "AUC prueba", "AUC CV",
                     "DE CV", "AUC temporal 2024-25", "ms/predicción"]
    st.dataframe(tabla.style.format({c: "{:.3f}" for c in tabla.columns[1:-1]} | {"ms/predicción": "{:.1f}"})
                 .highlight_max(subset=["AUC prueba", "AUC CV", "AUC temporal 2024-25"], color="#d6e6f9"),
                 hide_index=True, width="stretch")
    st.caption("Métricas con umbral 0,5 en el 20 % de prueba estratificado. Se selecciona el modelo con mayor "
               "AUC en validación cruzada. AUC temporal: entrena 2018-2023 y evalúa 2024-2025.")

    g1, g2 = st.columns(2)
    with g1:
        roc = pd.concat([pd.DataFrame({"fpr": v["fpr"], "tpr": v["tpr"], "Modelo": k}) for k, v in met["roc"].items()])
        roc["Seleccionado"] = roc.Modelo == met["modelo_seleccionado"]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=GRIS, strokeDash=[4, 3]).encode(x="x", y="y")
        otros = alt.Chart(roc[~roc.Seleccionado]).mark_line(color=GRIS, strokeWidth=1.5, opacity=0.8).encode(
            x=alt.X("fpr:Q", title="Tasa de falsos positivos"), y=alt.Y("tpr:Q", title="Sensibilidad"),
            detail="Modelo:N", tooltip=["Modelo"])
        mejor = alt.Chart(roc[roc.Seleccionado]).mark_line(color=AZUL, strokeWidth=3).encode(
            x="fpr:Q", y="tpr:Q", tooltip=["Modelo"])
        st.markdown(f"**Curva ROC** · <span style='color:{AZUL}'>━</span> {met['modelo_seleccionado']} "
                    f"(AUC {sel['auc']:.3f}) · <span style='color:{GRIS}'>━</span> otros 5 modelos",
                    unsafe_allow_html=True)
        st.altair_chart((diag + otros + mejor).properties(height=340), width="stretch")
    with g2:
        imp = (pd.Series(met["importancia_permutacion"]).sort_values(ascending=False).head(10)
               .rename_axis("Variable").reset_index(name="Caída de AUC"))
        st.markdown("**Variables más influyentes** (importancia por permutación)")
        st.altair_chart(alt.Chart(imp).mark_bar(color=AZUL, cornerRadiusEnd=4).encode(
            x=alt.X("Caída de AUC:Q"), y=alt.Y("Variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=["Variable", alt.Tooltip("Caída de AUC:Q", format=".4f")]).properties(height=340), width="stretch")

    st.markdown("**Matriz de confusión del modelo seleccionado (prueba, 808 ítems)**")
    m1, m2 = st.columns(2)
    for col, titulo, mc in [(m1, "Umbral estándar 0,50", sel["matriz_confusion"]),
                            (m2, f"Umbral de alerta {UMBRAL:.2f}", met["umbral_metricas"]["matriz_confusion"])]:
        col.markdown(f"*{titulo}*")
        col.dataframe(pd.DataFrame(mc, index=["Real: con buena pro", "Real: desierto"],
                                   columns=["Predicho: con buena pro", "Predicho: desierto"]), width="stretch")
    st.caption(f"Con el umbral de alerta se detecta el {met['umbral_metricas']['recall']:.0%} de los desiertos "
               f"(precisión {met['umbral_metricas']['precision']:.0%}): conviene revisar de más un ítem antes que "
               "dejar pasar uno que se declarará desierto.")

# ================================================================== 4. DATOS
with tab_dw:
    st.subheader("Data Warehouse embebido (SQLite, modelo estrella)")
    st.write("El DW se genera con `python ejecutar_todo.py` y viaja en el repositorio: no necesita SQL Server.")
    tablas = consultar_dw("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").name.tolist()
    conteos = pd.DataFrame([{"Tabla": t, "Filas": int(consultar_dw(f'SELECT COUNT(*) n FROM "{t}"').n[0])} for t in tablas])
    d1, d2 = st.columns([1, 2])
    d1.dataframe(conteos, hide_index=True, width="stretch")
    with d2:
        st.markdown("**Validación de cuadre fuente vs. DW**")
        st.dataframe(consultar_dw("SELECT * FROM etl_validacion"), hide_index=True, width="stretch")

    st.markdown("**Tasa de desiertos por dimensión** (consulta SQL al modelo estrella)")
    DIMS = {"Procedimiento": ("DimProcedimiento", "modalidad", "procedimiento_key"),
            "Unidad ejecutora": ("DimEntidad", "entidad", "entidad_key"),
            "Objeto": ("DimObjeto", "objeto", "objeto_key"),
            "Año": ("DimFecha", "anio", "fecha_key")}
    dim = st.radio("Dimensión", list(DIMS), horizontal=True)
    t, campo, clave = DIMS[dim]
    sql = (f"SELECT d.{campo} AS categoria, COUNT(*) AS items, AVG(f.desierto) AS tasa\n"
           f"FROM FactItemConvocado f JOIN {t} d ON d.{clave} = f.{clave}\nGROUP BY d.{campo} ORDER BY tasa DESC")
    res = consultar_dw(sql)
    res["categoria"] = res.categoria.astype(str)
    st.altair_chart(alt.Chart(res).mark_bar(color=AZUL, cornerRadiusEnd=4).encode(
        x=alt.X("tasa:Q", axis=alt.Axis(format="%", title="Tasa de desiertos")),
        y=alt.Y("categoria:N", sort=None if dim != "Año" else "ascending", title=None, axis=alt.Axis(labelLimit=320)),
        tooltip=[alt.Tooltip("categoria:N", title=dim), alt.Tooltip("tasa:Q", format=".1%"),
                 alt.Tooltip("items:Q", title="Ítems")]).properties(height=max(160, 28 * len(res))), width="stretch")
    with st.expander("Ver consulta SQL"):
        st.code(sql, language="sql")

    st.markdown("**Dataset analítico** (1 fila = 1 ítem convocado)")
    f1_, f2_ = st.columns(2)
    filtro_ent = f1_.multiselect("Unidad ejecutora", OPC["entidad"], placeholder="Todas las unidades")
    filtro_res = f2_.selectbox("Resultado", ["Todos", "Desierto/nulo/cancelado", "Con buena pro"])
    vista = df
    if filtro_ent:
        vista = vista[vista.entidad.isin(filtro_ent)]
    if filtro_res != "Todos":
        vista = vista[vista[TARGET] == int(filtro_res.startswith("Desierto"))]
    st.dataframe(vista, hide_index=True, width="stretch", height=320)
    st.download_button("Descargar CSV filtrado", vista.to_csv(index=False).encode("utf-8"),
                       "dataset_items_filtrado.csv", "text/csv")
    st.caption("Fuente: OECE – SEACE, datos abiertos OCDS (CC BY 4.0). Sin datos personales de postores.")
