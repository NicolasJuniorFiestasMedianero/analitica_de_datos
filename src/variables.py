"""
Construcción de las variables del modelo a partir de datos que el área usuaria conoce
ANTES de convocar. La usan la app (formulario) y el simulador; reproduce las mismas
fórmulas que 02_etl_dw.py y 03_dataset_ml.py.
"""
from datetime import date

import numpy as np
import pandas as pd

from config import PREDICTORES


def construir_registro(*, entidad, modalidad, objeto, segmento, unidad_medida, marco_especial,
                       n_convocatoria, valor_item, valor_proceso, cantidad, n_items_proceso,
                       posicion_item, fecha: date, dias_consultas, con_proyecto_inversion) -> pd.DataFrame:
    """Devuelve un DataFrame de 1 fila con las columnas PREDICTORES."""
    n_convocatoria = int(min(max(n_convocatoria, 1), 5))
    valor_proceso = max(valor_proceso, valor_item)
    fila = {
        "entidad": entidad, "modalidad": modalidad, "objeto": objeto, "segmento": segmento,
        "unidad_medida": unidad_medida,
        "log_valor_item": np.log10(valor_item) if valor_item > 0 else np.nan,
        "log_valor_proceso": np.log10(valor_proceso) if valor_proceso > 0 else np.nan,
        "log_cantidad": np.log10(cantidad) if cantidad > 0 else np.nan,
        "peso_item": min(valor_item / valor_proceso, 1.0) if valor_proceso > 0 else np.nan,
        "n_items_proceso": int(n_items_proceso), "posicion_item": int(min(posicion_item, n_items_proceso)),
        "n_convocatoria": n_convocatoria, "anio": fecha.year, "mes": fecha.month,
        "dias_consultas": np.nan if dias_consultas is None else float(dias_consultas),
        "marco_especial": int(bool(marco_especial)), "es_reconvocatoria": int(n_convocatoria > 1),
        "cierre_anio": int(fecha.month in (11, 12)), "emergencia_covid": int(fecha.year in (2020, 2021)),
        "sin_dato_consultas": int(dias_consultas is None),
        "con_proyecto_inversion": int(bool(con_proyecto_inversion)),
    }
    return pd.DataFrame([fila])[PREDICTORES]


# ---------------------------------------------------------------- Palancas prescriptivas
# Cada palanca transforma las variables de uno o varios ítems y el modelo estima el efecto.
# Se descartó "ampliar el periodo de consultas": el modelo asocia consultas largas con MÁS riesgo
# (los procesos complejos tienen consultas largas), es decir, confusión y no una palanca real.
def dividir_proceso(X: pd.DataFrame) -> pd.DataFrame:
    """Convocar el ítem en un proceso propio (no agrupado con otros ítems)."""
    X = X.copy()
    X["n_items_proceso"] = 1
    X["posicion_item"] = 1
    X["log_valor_proceso"] = X["log_valor_item"].fillna(X["log_valor_proceso"])
    X["peso_item"] = 1.0
    return X


def evitar_cierre_anio(X: pd.DataFrame, mes_destino: int = 4) -> pd.DataFrame:
    """Adelantar a `mes_destino` las convocatorias programadas para noviembre-diciembre."""
    X = X.copy()
    m = X["cierre_anio"] == 1
    X.loc[m, "mes"] = mes_destino
    X.loc[m, "cierre_anio"] = 0
    return X


PALANCAS = {
    "Convocar el ítem en un proceso propio": (dividir_proceso, lambda X: X["n_items_proceso"] > 1),
    "Convocar antes de noviembre": (evitar_cierre_anio, lambda X: X["cierre_anio"] == 1),
}
