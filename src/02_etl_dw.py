"""
PA2 - Analítica de Datos (GRUPO 04)
Paso 2: ETL -> DATA WAREHOUSE EMBEBIDO (modelo estrella en SQLite, sin servidor).

El DW del PA1 necesitaba SQL Server + SSIS. Aquí el mismo proceso (extraer, limpiar, cargar
dimensiones y hechos, validar cuadre) corre en Python y produce UN ARCHIVO portable:

Entrada : data/raw/*.csv            (generados por 01_preparar_fuente.py)
Salida  : data/dw/dw_gore.sqlite    -> DimEntidad, DimProcedimiento, DimObjeto, DimSegmento,
                                       DimFecha, DimProceso, FactItemConvocado, etl_log, etl_validacion
          data/processed/reporte_calidad.txt -> decisiones de limpieza documentadas

Cada ejecución reconstruye el DW desde cero (idempotente) dentro de una transacción.
Grano de FactItemConvocado: un ítem convocado con resultado final.

Variable objetivo (target):
  desierto = 1 si el ítem terminó DESIERTO, NULO o CANCELADO (no se contrató y hay que reconvocar)
  desierto = 0 si el ítem obtuvo buena pro (CONTRATADO, CONSENTIDO, ADJUDICADO)
  Se EXCLUYEN los ítems sin resultado final (CONVOCADO, SUSPENDIDO, RETROTRAÍDO, etc.).

Regla anti-fuga de información: todos los predictores se conocen el DÍA DE LA CONVOCATORIA.
El N.° de postores se guarda solo para EDA (se conoce después) y NO se usa en el modelo.

Uso:  python -I src/02_etl_dw.py
"""
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
OUT = RAIZ / "data" / "processed"
DW = RAIZ / "data" / "dw" / "dw_gore.sqlite"
OUT.mkdir(parents=True, exist_ok=True)
DW.parent.mkdir(parents=True, exist_ok=True)
INICIO = time.time()
log = []


def nota(msg: str) -> None:
    print(msg)
    log.append(msg)


def leer(n):
    return pd.read_csv(RAW / f"{n}.csv", dtype=str, keep_default_na=False, encoding="utf-8")


procesos, items, postores = leer("procesos"), leer("items"), leer("postores_proceso")
segmentos = leer("catalogo_segmentos_cubso")
nota(f"Fuente: {len(procesos)} procesos, {len(items)} ítems")

# ---------------------------------------------------------------- 1. Target
POSITIVOS = {"DESIERTO", "NULO", "CANCELADO"}
NEGATIVOS = {"CONTRATADO", "CONSENTIDO", "ADJUDICADO"}
nota("Distribución statusDetails: " + items.statusDetails.value_counts().to_dict().__str__())
excluir = ~items.statusDetails.isin(POSITIVOS | NEGATIVOS)
nota(f"[Limpieza] Se excluyen {excluir.sum()} ítems sin resultado final "
     f"({sorted(items.loc[excluir, 'statusDetails'].unique())})")
items = items[~excluir].copy()
items["desierto"] = items.statusDetails.isin(POSITIVOS).astype(int)

# ---------------------------------------------------------------- 2. Unión ítem-proceso
df = items.merge(procesos, left_on="main_id", right_on="id", suffixes=("_item", "_proc"), how="left",
                 validate="many_to_one")
assert df["ocid"].notna().all(), "Hay ítems sin proceso"
df = df.merge(postores, on="main_id", how="left")

# ---------------------------------------------------------------- 3. Variables
num = lambda s: pd.to_numeric(s.replace("", np.nan), errors="coerce")

# 3.1 Entidad (unidad ejecutora) y tipo de unidad
def entidad_corta(n: str) -> str:
    n = n.upper()
    reglas = [("LAS MERCEDES", "Hospital Las Mercedes"), ("BELEN", "Hospital Belén"),
              ("HOSPITAL REGIONAL LAMBAYEQUE", "Hospital Regional Lambayeque"),
              ("OLMOS", "PE Olmos-Tinajones"), ("AGRICULTURA", "Agricultura"),
              ("TRANSPORTES", "Transportes"), ("SALUD", "Gerencia de Salud"),
              ("COLEGIO MILITAR", "Colegio Militar"), ("UGEL LAMBAYEQUE", "UGEL Lambayeque"),
              ("UGEL FERRE", "UGEL Ferreñafe"), ("PORTUARIA", "Autoridad Portuaria"),
              ("GERENCIA REGIONAL DE EDUCACION", "Gerencia de Educación"),
              ("EDUCACION", "Gerencia de Educación"), ("SEDE CENTRAL", "Sede Central")]
    for patron, corto in reglas:
        if patron in n:
            return corto
    return "Otra"


def tipo_unidad(e: str) -> str:
    if e.startswith("Hospital"): return "Hospital"
    if e in ("Gerencia de Salud",): return "Salud"
    if e in ("Gerencia de Educación", "UGEL Lambayeque", "UGEL Ferreñafe", "Colegio Militar"): return "Educación"
    if e == "PE Olmos-Tinajones": return "Proyecto especial"
    if e == "Sede Central": return "Sede Central"
    return "Sectorial (Agric./Transp./Otros)"


df["entidad"] = df.buyer_name.map(entidad_corta)
df["tipo_unidad"] = df.entidad.map(tipo_unidad)

# 3.2 Modalidad (procedimiento) agrupada en familias + marco normativo especial
def familia(p: str) -> str:
    p = p.lower()
    if "subasta" in p: return "Subasta Inversa"
    if "comparaci" in p: return "Comparación de Precios"
    if "directa" in p: return "Contratación Directa"
    if "procedimiento especial" in p: return "Procedimiento Especial"
    if "licitaci" in p and "abreviada" in p: return "Licitación Pública Abreviada"
    if "licitaci" in p: return "Licitación Pública"
    if "concurso" in p and "abreviado" in p: return "Concurso Público Abreviado"
    if "concurso p" in p: return "Concurso Público"
    if "adjudicaci" in p and "simplificada" in p: return "Adjudicación Simplificada"
    return "Otros"


df["modalidad"] = df.tender_procurementMethodDetails.map(familia)
df["marco_especial"] = df.tender_procurementMethodDetails.str.contains(
    r"Decreto|Ley N|Homologaci|R[eé]gimen|Especial", case=False, regex=True).astype(int)

# 3.3 Objeto
df["objeto"] = df.tender_mainProcurementCategory.map(
    {"goods": "Bienes", "services": "Servicios", "works": "Obras"}).fillna("Sin dato")

# 3.4 Número de convocatoria: sufijo final del código del proceso (AS-SM-25-2018-XXX-1 -> 1)
n_conv = num(df.tender_title.str.extract(r"-(\d{1,2})\s*$")[0])
nota(f"[Limpieza] N.° de convocatoria no legible en {n_conv.isna().sum()} ítems -> se imputa 1")
df["n_convocatoria"] = n_conv.fillna(1).clip(upper=5).astype(int)  # >5 se agrupa en 5
df.loc[df.tender_procurementMethodDetails.str.contains("Desierto", case=False), "n_convocatoria"] = \
    df["n_convocatoria"].clip(lower=2)
df["es_reconvocatoria"] = (df.n_convocatoria > 1).astype(int)

# 3.5 Segmento CUBSO (rubro)
df["cod_segmento"] = df.classification_id.str[:2].where(df.classification_id.str.len() >= 2, "00")
df = df.merge(segmentos, on="cod_segmento", how="left")
df["segmento"] = df.segmento.fillna("Sin clasificar")
nota(f"[Limpieza] {(df.cod_segmento == '00').sum()} ítems sin código CUBSO -> 'Sin clasificar'")

# 3.6 Montos y cantidades
df["valor_item"] = num(df.totalValue_amount)
df["valor_proceso"] = num(df.tender_value_amount_PEN)
df["cantidad"] = num(df.quantity)
for c in ("valor_item", "valor_proceso", "cantidad"):
    ceros = (df[c] <= 0).sum()
    if ceros:
        nota(f"[Limpieza] {c}: {ceros} valores <= 0 -> NaN (se imputan con la mediana en el pipeline)")
    df.loc[df[c] <= 0, c] = np.nan
df["log_valor_item"] = np.log10(df.valor_item)
df["log_valor_proceso"] = np.log10(df.valor_proceso)
df["log_cantidad"] = np.log10(df.cantidad)
df["peso_item"] = (df.valor_item / df.valor_proceso).clip(upper=1)
df["n_items_proceso"] = df.groupby("main_id").main_id.transform("size")
df["posicion_item"] = num(df.position).fillna(1).astype(int)
df["unidad_medida"] = df.unit_name.where(df.unit_name.isin(["Unidad", "Servicio", "Galon"]), "Otra")

# 3.7 Tiempo
f = pd.to_datetime(df.tender_datePublished.str[:10], errors="coerce")
df["fecha_convocatoria"] = f.dt.date
df["anio"] = f.dt.year
df["mes"] = f.dt.month
df["trimestre"] = f.dt.quarter
df["dia_semana"] = f.dt.dayofweek
df["cierre_anio"] = df.mes.isin([11, 12]).astype(int)          # presión por ejecutar presupuesto
df["emergencia_covid"] = df.anio.isin([2020, 2021]).astype(int)
df["dias_consultas"] = num(df.tender_enquiryPeriod_durationInDays)
df["sin_dato_consultas"] = df.dias_consultas.isna().astype(int)
df["con_proyecto_inversion"] = (df.planning_budget_project != "").astype(int)

# Solo para EDA (post-convocatoria, NO predictor)
df["n_postores"] = num(df.n_postores).fillna(0).astype(int)

# ---------------------------------------------------------------- 4. Duplicados
# Un mismo ítem SEACE puede republicarse en varios OCID (p. ej. ...-10353-59, -63, -64).
# Se conserva la publicación más reciente (mayor correlativo del OCID), que tiene el estado vigente.
antes = len(df)
df["_corr"] = num(df.ocid.str.extract(r"-(\d+)$")[0])
df = df.sort_values(["id_item", "_corr"]).drop_duplicates(subset=["id_item"], keep="last").drop(columns="_corr")
nota(f"[Limpieza] Ítems republicados en varios OCID: se eliminan {antes - len(df)} versiones antiguas")


# ---------------------------------------------------------------- 5. Dimensiones (Kimball)
def dimension(cols: list, clave: str, desconocido: dict) -> pd.DataFrame:
    """Dimensión con clave subrogada 1..n y miembro Desconocido = 0 (igual que en el PA1)."""
    d = df[cols].drop_duplicates().sort_values(cols).reset_index(drop=True)
    d.insert(0, clave, d.index + 1)
    return pd.concat([pd.DataFrame([{clave: 0, **desconocido}]), d], ignore_index=True)


dim_entidad = dimension(["entidad", "tipo_unidad"], "entidad_key",
                        {"entidad": "Desconocido", "tipo_unidad": "Desconocido"})
df["procedimiento"] = df.tender_procurementMethodDetails.replace("", "Sin dato")
dim_proced = dimension(["procedimiento", "modalidad", "marco_especial"], "procedimiento_key",
                       {"procedimiento": "Desconocido", "modalidad": "Desconocido", "marco_especial": 0})
dim_objeto = dimension(["objeto"], "objeto_key", {"objeto": "Desconocido"})
dim_segmento = dimension(["cod_segmento", "segmento"], "segmento_key",
                         {"cod_segmento": "--", "segmento": "Desconocido"})

# DimFecha: calendario completo (tipo 0, estática)
cal = pd.DataFrame({"fecha": pd.date_range("2018-01-01", "2025-12-31", freq="D")})
cal.insert(0, "fecha_key", cal.fecha.dt.strftime("%Y%m%d").astype(int))
cal["anio"], cal["trimestre"], cal["mes"] = cal.fecha.dt.year, cal.fecha.dt.quarter, cal.fecha.dt.month
cal["dia_semana"] = cal.fecha.dt.dayofweek
cal["cierre_anio"] = cal.mes.isin([11, 12]).astype(int)
cal["emergencia_covid"] = cal.anio.isin([2020, 2021]).astype(int)
cal["fecha"] = cal.fecha.dt.strftime("%Y-%m-%d")
dim_fecha = cal

# DimProceso: atributos del procedimiento (nivel proceso, compartidos por sus ítems)
df["dias_consultas_"] = df["dias_consultas"]
dim_proceso = (df[["ocid", "tender_title", "n_convocatoria", "n_items_proceso", "valor_proceso",
                   "dias_consultas_", "con_proyecto_inversion", "n_postores"]]
               .drop_duplicates("ocid").rename(columns={"tender_title": "codigo_proceso",
                                                         "dias_consultas_": "dias_consultas"})
               .sort_values("ocid").reset_index(drop=True))
dim_proceso.insert(0, "proceso_key", dim_proceso.index + 1)


def clave(dim, cols, nombre):
    return df[cols].merge(dim[cols + [nombre]], on=cols, how="left")[nombre].fillna(0).astype(int).values


# ---------------------------------------------------------------- 6. Tabla de hechos
fact = pd.DataFrame({
    "id_item": df.id_item.values,
    "fecha_key": pd.to_datetime(df.fecha_convocatoria).dt.strftime("%Y%m%d").astype(int).values,
    "entidad_key": clave(dim_entidad, ["entidad", "tipo_unidad"], "entidad_key"),
    "procedimiento_key": clave(dim_proced, ["procedimiento", "modalidad", "marco_especial"], "procedimiento_key"),
    "objeto_key": clave(dim_objeto, ["objeto"], "objeto_key"),
    "segmento_key": clave(dim_segmento, ["cod_segmento", "segmento"], "segmento_key"),
    "proceso_key": clave(dim_proceso, ["ocid"], "proceso_key"),
    "descripcion_item": df.description.values,
    "unidad_medida": df.unidad_medida.values,
    "posicion_item": df.posicion_item.values,
    "cantidad": df.cantidad.values,               # medida aditiva
    "valor_item": df.valor_item.values,           # medida aditiva (S/)
    "estado_final": df.statusDetails.values,
    "desierto": df.desierto.values,               # medida aditiva (conteo de desiertos)
})

# ---------------------------------------------------------------- 7. Carga al DW (transacción única)
DDL = """
CREATE TABLE DimEntidad (entidad_key INTEGER PRIMARY KEY, entidad TEXT NOT NULL, tipo_unidad TEXT NOT NULL);
CREATE TABLE DimProcedimiento (procedimiento_key INTEGER PRIMARY KEY, procedimiento TEXT NOT NULL,
    modalidad TEXT NOT NULL, marco_especial INTEGER NOT NULL);
CREATE TABLE DimObjeto (objeto_key INTEGER PRIMARY KEY, objeto TEXT NOT NULL);
CREATE TABLE DimSegmento (segmento_key INTEGER PRIMARY KEY, cod_segmento TEXT NOT NULL, segmento TEXT NOT NULL);
CREATE TABLE DimFecha (fecha_key INTEGER PRIMARY KEY, fecha TEXT NOT NULL, anio INTEGER, trimestre INTEGER,
    mes INTEGER, dia_semana INTEGER, cierre_anio INTEGER, emergencia_covid INTEGER);
CREATE TABLE DimProceso (proceso_key INTEGER PRIMARY KEY, ocid TEXT UNIQUE NOT NULL, codigo_proceso TEXT,
    n_convocatoria INTEGER, n_items_proceso INTEGER, valor_proceso REAL, dias_consultas REAL,
    con_proyecto_inversion INTEGER, n_postores INTEGER);
CREATE TABLE FactItemConvocado (
    id_item TEXT PRIMARY KEY,
    fecha_key INTEGER NOT NULL REFERENCES DimFecha(fecha_key),
    entidad_key INTEGER NOT NULL REFERENCES DimEntidad(entidad_key),
    procedimiento_key INTEGER NOT NULL REFERENCES DimProcedimiento(procedimiento_key),
    objeto_key INTEGER NOT NULL REFERENCES DimObjeto(objeto_key),
    segmento_key INTEGER NOT NULL REFERENCES DimSegmento(segmento_key),
    proceso_key INTEGER NOT NULL REFERENCES DimProceso(proceso_key),
    descripcion_item TEXT, unidad_medida TEXT, posicion_item INTEGER,
    cantidad REAL, valor_item REAL, estado_final TEXT, desierto INTEGER NOT NULL);
CREATE INDEX ix_fact_fecha ON FactItemConvocado(fecha_key);
CREATE INDEX ix_fact_entidad ON FactItemConvocado(entidad_key);
CREATE TABLE etl_log (ejecucion TEXT, tabla TEXT, filas INTEGER);
CREATE TABLE etl_validacion (control TEXT, fuente REAL, dw REAL, cuadra TEXT);
"""
if DW.exists():
    DW.unlink()
con = sqlite3.connect(DW)
con.execute("PRAGMA foreign_keys = ON")
ejec = datetime.now().isoformat(timespec="seconds")
with con:
    con.executescript(DDL)
    cargas = [("DimEntidad", dim_entidad), ("DimProcedimiento", dim_proced), ("DimObjeto", dim_objeto),
              ("DimSegmento", dim_segmento), ("DimFecha", dim_fecha), ("DimProceso", dim_proceso),
              ("FactItemConvocado", fact)]
    for tabla, datos in cargas:
        datos.to_sql(tabla, con, if_exists="append", index=False)
        con.execute("INSERT INTO etl_log VALUES (?,?,?)", (ejec, tabla, len(datos)))
        nota(f"[Carga] {tabla:18s} {len(datos):>6} filas")

    # Validación de cuadre fuente (limpia) vs DW, como etl.usp_Validacion del PA1
    q = lambda s: con.execute(s).fetchone()[0]
    controles = [
        ("Ítems con resultado final", len(df), q("SELECT COUNT(*) FROM FactItemConvocado")),
        ("Ítems desiertos/nulos/cancelados", int(df.desierto.sum()), q("SELECT SUM(desierto) FROM FactItemConvocado")),
        ("Valor referencial ítems (S/)", round(float(df.valor_item.sum()), 2),
         round(q("SELECT SUM(valor_item) FROM FactItemConvocado"), 2)),
        ("Procesos", df.ocid.nunique(), q("SELECT COUNT(*) FROM DimProceso")),
        ("Hechos con clave Desconocido (0)", 0, q(
            "SELECT COUNT(*) FROM FactItemConvocado WHERE entidad_key=0 OR procedimiento_key=0 "
            "OR objeto_key=0 OR segmento_key=0")),
    ]
    for nombre, fuente, dw in controles:
        ok = "Sí" if abs(fuente - dw) < 0.01 else "NO"
        con.execute("INSERT INTO etl_validacion VALUES (?,?,?,?)", (nombre, fuente, dw, ok))
        nota(f"[Validación] {nombre:34s} fuente={fuente:>16,} DW={dw:>16,} cuadra={ok}")
con.execute("VACUUM")
con.close()
assert all(abs(f - d) < 0.01 for _, f, d in controles), "El DW no cuadra con la fuente"

nota(f"DW generado: {DW.name} ({DW.stat().st_size / 1e6:.1f} MB) en {time.time() - INICIO:.1f} s | "
     f"desierto=1: {int(df.desierto.sum())} ({df.desierto.mean():.1%})")
(OUT / "reporte_calidad.txt").write_text("\n".join(log), encoding="utf-8")
