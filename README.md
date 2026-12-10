# analitica_de_datos

**PA2 – Perfil de proyecto de análisis de datos empresariales** · Analítica de Datos · USS 2026-II · Grupo 04

**Caso:** el 29 % de los ítems que convoca el Gobierno Regional de Lambayeque termina **desierto, nulo o
cancelado**, lo que obliga a reconvocar y retrasa la atención de hospitales, colegios y obras.
El proyecto predice, **antes de convocar**, la probabilidad de que un ítem quede desierto y propone acciones
para evitarlo.

## Proyecto independiente (sin servidores)
El PA1 dependía de SQL Server + SSIS. El PA2 corre completo con Python y archivos del propio repositorio:

```
data/raw/*.csv ──► ETL (Python) ──► Data Warehouse embebido ──► dataset ML ──► 6 modelos ──► app web
  fuente OCDS        02_etl_dw.py     data/dw/dw_gore.sqlite     03_dataset_ml   04_entrenar   app/
                                       (modelo estrella)
```

| Paso | Script | Salida |
|---|---|---|
| 1 | `src/01_preparar_fuente.py` | `data/raw/` – fuente filtrada y anonimizada + checksums |
| 2 | `src/02_etl_dw.py` | `data/dw/dw_gore.sqlite` – 6 dimensiones + `FactItemConvocado`, bitácora y validación de cuadre |
| 3 | `src/03_dataset_ml.py` | `data/processed/dataset_items.csv` + diccionario de datos |
| 4 | `src/04_entrenar_modelos.py` | `models/modelo_final.joblib`, `models/metricas.json`, `reports/figuras/` |

```bash
pip install -r requirements.txt
python ejecutar_todo.py          # regenera DW, dataset y modelos (~20 s)
```

El DW es un único archivo SQLite: se abre con Python (`sqlite3`), DB Browser for SQLite, DBeaver o Power BI
(conector ODBC SQLite), sin instalar ningún servidor.

## Datos
OECE – SEACE, datos abiertos OCDS, licencia CC BY 4.0 – https://data.open-contracting.org/en/publication/135.
Detalle y mejoras de calidad en [`data/README_datos.md`](data/README_datos.md).

## Equipo
Fiestas Medianero Nicolas Junior · Salazar Severino William Francisco · Diaz Zegarra Jesús Alberto ·
Burga Zapata Enzo Fabian — Docente: Arcila Diaz Juan Carlos
