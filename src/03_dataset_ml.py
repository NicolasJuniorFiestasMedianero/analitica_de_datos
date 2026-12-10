"""
PA2 - Analítica de Datos (GRUPO 04)
Paso 3: Del DATA WAREHOUSE embebido al DATASET DE MACHINE LEARNING.

Consulta el modelo estrella (data/dw/dw_gore.sqlite) con SQL estándar, deriva las variables
del modelo y genera:
  data/processed/dataset_items.csv     -> 1 fila = 1 ítem convocado (EDA, modelado y app)
  data/processed/diccionario_datos.csv -> variable, descripción, tipo, rol, dominio, completitud

Regla anti-fuga: todos los predictores se conocen el DÍA DE LA CONVOCATORIA.
n_postores y estado_final se conservan solo para el EDA.

Uso:  python -I src/03_dataset_ml.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DW = RAIZ / "data" / "dw" / "dw_gore.sqlite"
OUT = RAIZ / "data" / "processed"

CONSULTA = """
SELECT f.id_item, p.ocid, p.codigo_proceso, d.fecha AS fecha_convocatoria, f.descripcion_item,
       e.entidad, e.tipo_unidad, pr.modalidad, pr.marco_especial, o.objeto,
       s.segmento, s.cod_segmento, f.unidad_medida,
       p.n_convocatoria, f.valor_item, p.valor_proceso, f.cantidad,
       p.n_items_proceso, f.posicion_item,
       d.anio, d.mes, d.trimestre, d.dia_semana, d.cierre_anio, d.emergencia_covid,
       p.dias_consultas, p.con_proyecto_inversion,
       p.n_postores, f.estado_final, f.desierto
FROM FactItemConvocado f
JOIN DimFecha d          ON d.fecha_key = f.fecha_key
JOIN DimEntidad e        ON e.entidad_key = f.entidad_key
JOIN DimProcedimiento pr ON pr.procedimiento_key = f.procedimiento_key
JOIN DimObjeto o         ON o.objeto_key = f.objeto_key
JOIN DimSegmento s       ON s.segmento_key = f.segmento_key
JOIN DimProceso p        ON p.proceso_key = f.proceso_key
ORDER BY d.fecha, f.id_item
"""

with sqlite3.connect(DW) as con:
    df = pd.read_sql_query(CONSULTA, con)

# Variables derivadas (ingeniería de características)
df["es_reconvocatoria"] = (df.n_convocatoria > 1).astype(int)
df["log_valor_item"] = np.log10(df.valor_item)
df["log_valor_proceso"] = np.log10(df.valor_proceso)
df["log_cantidad"] = np.log10(df.cantidad)
df["peso_item"] = (df.valor_item / df.valor_proceso).clip(upper=1)
df["sin_dato_consultas"] = df.dias_consultas.isna().astype(int)

ORDEN = ["id_item", "ocid", "codigo_proceso", "fecha_convocatoria", "descripcion_item",
         "entidad", "tipo_unidad", "modalidad", "marco_especial", "objeto", "segmento", "cod_segmento",
         "unidad_medida", "n_convocatoria", "es_reconvocatoria",
         "valor_item", "valor_proceso", "cantidad", "log_valor_item", "log_valor_proceso", "log_cantidad",
         "peso_item", "n_items_proceso", "posicion_item",
         "anio", "mes", "trimestre", "dia_semana", "cierre_anio", "emergencia_covid",
         "dias_consultas", "sin_dato_consultas", "con_proyecto_inversion",
         "n_postores", "estado_final", "desierto"]
df = df[ORDEN]
df.to_csv(OUT / "dataset_items.csv", index=False, encoding="utf-8")
print(f"Dataset ML: {df.shape[0]} filas x {df.shape[1]} columnas | desierto=1: {df.desierto.mean():.1%}")

# ---------------------------------------------------------------- Diccionario de datos
ROL = {"desierto": "Target"}
ROL.update({c: "Identificador" for c in ["id_item", "ocid", "codigo_proceso", "fecha_convocatoria", "descripcion_item"]})
ROL.update({c: "Solo EDA (se conoce después de convocar)" for c in ["n_postores", "estado_final"]})
ROL.update({c: "Variable base (el modelo usa su log10)" for c in ["valor_item", "valor_proceso", "cantidad"]})
ROL.update({"cod_segmento": "Código (el modelo usa 'segmento')", "tipo_unidad": "Agrupación (EDA)",
            "trimestre": "Derivada de mes (EDA)", "dia_semana": "EDA"})
ORIGEN = {c: "FactItemConvocado" for c in ["id_item", "descripcion_item", "unidad_medida", "posicion_item",
                                           "cantidad", "valor_item", "estado_final", "desierto"]}
ORIGEN.update({c: "DimProceso" for c in ["ocid", "codigo_proceso", "n_convocatoria", "valor_proceso",
                                         "n_items_proceso", "dias_consultas", "con_proyecto_inversion", "n_postores"]})
ORIGEN.update({c: "DimFecha" for c in ["fecha_convocatoria", "anio", "mes", "trimestre", "dia_semana",
                                       "cierre_anio", "emergencia_covid"]})
ORIGEN.update({"entidad": "DimEntidad", "tipo_unidad": "DimEntidad", "modalidad": "DimProcedimiento",
               "marco_especial": "DimProcedimiento", "objeto": "DimObjeto", "segmento": "DimSegmento",
               "cod_segmento": "DimSegmento"})
DESC = {
    "id_item": "Id. del ítem en SEACE", "ocid": "Id. OCDS del proceso", "codigo_proceso": "Nomenclatura del proceso",
    "fecha_convocatoria": "Fecha de publicación de la convocatoria", "descripcion_item": "Descripción del ítem",
    "entidad": "Unidad ejecutora del GORE", "tipo_unidad": "Agrupación de la unidad ejecutora",
    "modalidad": "Familia del procedimiento de selección",
    "marco_especial": "1 = DU, ley especial, homologación o régimen especial",
    "objeto": "Bienes / Servicios / Obras", "segmento": "Segmento CUBSO (UNSPSC) del ítem",
    "cod_segmento": "Código CUBSO de 2 dígitos", "unidad_medida": "Unidad de medida agrupada",
    "n_convocatoria": "N.° de convocatoria del proceso (1 = primera; tope 5)",
    "es_reconvocatoria": "1 = el proceso ya fue convocado antes", "valor_item": "Valor referencial del ítem (S/)",
    "valor_proceso": "Valor referencial del proceso (S/)", "cantidad": "Cantidad solicitada",
    "log_valor_item": "log10 del valor del ítem", "log_valor_proceso": "log10 del valor del proceso",
    "log_cantidad": "log10 de la cantidad", "peso_item": "Valor del ítem / valor del proceso",
    "n_items_proceso": "N.° de ítems del proceso", "posicion_item": "Posición del ítem en el proceso",
    "anio": "Año de convocatoria", "mes": "Mes de convocatoria", "trimestre": "Trimestre",
    "dia_semana": "0 = lunes … 6 = domingo", "cierre_anio": "1 = convocado en nov.-dic.",
    "emergencia_covid": "1 = convocado en 2020-2021", "dias_consultas": "Duración del periodo de consultas (días)",
    "sin_dato_consultas": "1 = sin periodo de consultas registrado",
    "con_proyecto_inversion": "1 = financiado con proyecto de inversión",
    "n_postores": "N.° de participantes registrados", "estado_final": "Estado del ítem en SEACE",
    "desierto": "1 = desierto/nulo/cancelado, 0 = con buena pro",
}
filas = []
for c in df.columns:
    s = df[c]
    if not pd.api.types.is_numeric_dtype(s):
        tipo = "Categórica nominal" if s.nunique() < 60 else "Texto / Id."
        dominio, ejemplo = f"{s.nunique()} categorías", str(s.dropna().iloc[0])[:40]
    else:
        tipo = "Binaria (0/1)" if set(s.dropna().unique()) <= {0, 1} else (
            "Numérica discreta" if pd.api.types.is_integer_dtype(s) else "Numérica continua")
        dominio = f"{s.min():,.2f} – {s.max():,.2f}"
        ejemplo = f"{s.dropna().iloc[0]:,.2f}" if tipo == "Numérica continua" else str(s.dropna().iloc[0])
    filas.append({"variable": c, "descripcion": DESC.get(c, ""), "origen_dw": ORIGEN.get(c, "Derivada (paso 3)"),
                  "tipo": tipo, "rol": ROL.get(c, "Predictor"), "ejemplo": ejemplo, "dominio": dominio,
                  "completitud_%": round(100 * s.notna().mean(), 1)})
pd.DataFrame(filas).to_csv(OUT / "diccionario_datos.csv", index=False, encoding="utf-8")
print("Diccionario:", OUT / "diccionario_datos.csv")
