# Datos del PA2 – independientes de la base de datos

El PA2 **no requiere SQL Server**. Todo el análisis, el modelo y la app leen archivos planos de esta carpeta.

| Archivo | Filas | Descripción |
|---|---|---|
| `raw/procesos.csv` | 3 373 | Procedimientos de selección del GORE Lambayeque (2018-2025) |
| `raw/items.csv` | 4 276 | Ítems convocados con su estado final en SEACE |
| `raw/postores_proceso.csv` | 3 065 | N.° de postores por proceso (agregado, **sin nombres ni RUC**) |
| `raw/catalogo_segmentos_cubso.csv` | 56 | Segmentos CUBSO/UNSPSC (antes vivía en el SQL del PA1) |
| `raw/CHECKSUMS.txt` | – | Huella SHA-256 de cada archivo fuente (trazabilidad) |
| `dw/dw_gore.sqlite` | – | **Data Warehouse embebido** (estrella): 6 dimensiones + FactItemConvocado, `etl_log`, `etl_validacion` |
| `processed/dataset_items.csv` | 4 040 | **Dataset analítico**: 1 fila = 1 ítem convocado con resultado final |
| `processed/diccionario_datos.csv` | 36 | Variable, tipo, rol, ejemplo, dominio y % de completitud |
| `processed/reporte_calidad.txt` | – | Decisiones de limpieza con su conteo |

**Fuente:** OECE – SEACE, datos abiertos OCDS (`peru_oece_bulk`), licencia CC BY 4.0,
https://data.open-contracting.org/en/publication/135. Filtrado al pliego 452 (GORE Lambayeque) con
`PA1_Analitica/scripts/01_extraer_ocds.py`.

## Reconstrucción (un comando por paso)
```bash
python -I src/01_preparar_fuente.py ../PA1_Analitica/fuente_gore   # solo si se cambia la fuente
python -I src/02_etl_dw.py         # ETL -> Data Warehouse embebido data/dw/dw_gore.sqlite (+ validación)
python -I src/03_dataset_ml.py     # consulta SQL al DW -> dataset + diccionario
python -I src/04_entrenar_modelos.py  # modelos, métricas y figuras
# o todo junto:  python ejecutar_todo.py
```

## Mejoras respecto al PA1
1. **Independencia:** el DW ya no vive en SQL Server: el ETL en Python genera un archivo SQLite portable que viaja con el proyecto y se regenera con un comando.
2. **Privacidad:** se descartan `parties.csv` (teléfonos, correos) y los nombres de postores; solo se guarda el conteo.
3. **Deduplicación correcta:** ítems republicados en varios OCID → se conserva la publicación más reciente (26 casos).
4. **Target limpio:** se excluyen 210 ítems sin resultado final (en curso, suspendidos, retrotraídos).
5. **Anti-fuga:** los predictores se conocen el día de la convocatoria; `n_postores` solo se usa en el EDA.
6. **Trazabilidad:** checksums SHA-256 y reporte de calidad generado automáticamente.
