"""Configuración compartida por el entrenamiento, el notebook y la app (una sola fuente de verdad)."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATASET = RAIZ / "data" / "processed" / "dataset_items.csv"
MODELOS = RAIZ / "models"
FIGURAS = RAIZ / "reports" / "figuras"

TARGET = "desierto"
CATEGORICAS = ["entidad", "modalidad", "objeto", "segmento", "unidad_medida"]
NUMERICAS = ["log_valor_item", "log_valor_proceso", "log_cantidad", "peso_item", "n_items_proceso",
             "posicion_item", "n_convocatoria", "anio", "mes", "dias_consultas"]
BINARIAS = ["marco_especial", "es_reconvocatoria", "cierre_anio", "emergencia_covid",
            "sin_dato_consultas", "con_proyecto_inversion"]
PREDICTORES = CATEGORICAS + NUMERICAS + BINARIAS
SEMILLA = 42
