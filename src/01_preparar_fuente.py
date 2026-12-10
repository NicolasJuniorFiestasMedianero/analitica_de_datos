"""
PA2 - Analítica de Datos (GRUPO 04)
Paso 1: Preparar la fuente de datos AUTOCONTENIDA del proyecto (sin SQL Server).

Toma los CSV OCDS ya filtrados al GORE Lambayeque (salida de 01_extraer_ocds.py del PA1)
y deja en data/raw/ solo lo necesario para el análisis, sin datos personales:

  procesos.csv        <- main.csv          (1 fila por procedimiento de selección)
  items.csv           <- tender_items.csv  (1 fila por ítem convocado)
  postores_proceso.csv<- tender_tenderers.csv agregado (N.° de postores por proceso;
                         se descartan nombres/RUC para no exponer personas naturales)

Fuente original: OECE – SEACE, datos abiertos OCDS (licencia CC BY 4.0)
https://data.open-contracting.org/en/publication/135

Uso:  python -I src/01_preparar_fuente.py <carpeta_fuente_gore>
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "raw"
SALIDA.mkdir(parents=True, exist_ok=True)

FUENTE = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ.parent / "PA1_Analitica" / "fuente_gore"

COLS_PROCESO = [
    "id", "ocid", "buyer_id", "buyer_name", "tender_id", "tender_title",
    "tender_mainProcurementCategory", "tender_procurementMethodDetails",
    "tender_procurementMethod", "tender_description", "tender_datePublished",
    "tender_value_amount_PEN", "tender_enquiryPeriod_durationInDays",
    "planning_budget_project",
]
COLS_ITEM = [
    "id", "main_id", "main_ocid", "position", "description", "quantity", "unit_name",
    "totalValue_amount", "classification_id", "classification_description",
    "status", "statusDetails",
]


def leer(nombre: str) -> pd.DataFrame:
    return pd.read_csv(FUENTE / f"{nombre}.csv", dtype=str, keep_default_na=False, encoding="utf-8")


procesos = leer("main")[COLS_PROCESO]
items = leer("tender_items")[COLS_ITEM]
postores = (leer("tender_tenderers")
            .groupby("main_id").size().rename("n_postores").reset_index())

procesos.to_csv(SALIDA / "procesos.csv", index=False, encoding="utf-8")
items.to_csv(SALIDA / "items.csv", index=False, encoding="utf-8")
postores.to_csv(SALIDA / "postores_proceso.csv", index=False, encoding="utf-8")

# Huella SHA-256 para trazabilidad (permite verificar que nadie alteró la fuente)
with open(SALIDA / "CHECKSUMS.txt", "w", encoding="utf-8") as f:
    for p in sorted(SALIDA.glob("*.csv")):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        f.write(f"{h}  {p.name}\n")
        print(f"{p.name:24s} {len(pd.read_csv(p, dtype=str)):>6} filas  sha256={h[:12]}…")
