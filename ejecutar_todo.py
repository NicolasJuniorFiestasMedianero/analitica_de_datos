"""
Ejecuta TODO el proyecto de punta a punta, sin servidores ni bases externas:

  fuente CSV -> ETL -> Data Warehouse embebido (SQLite) -> dataset ML -> 6 modelos -> modelo final

Uso:  python ejecutar_todo.py            (desde la carpeta del proyecto)
      python ejecutar_todo.py --fuente <carpeta_fuente_gore>   (re-extrae la fuente)
"""
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
PASOS = ["02_etl_dw.py", "03_dataset_ml.py", "04_entrenar_modelos.py"]
if "--fuente" in sys.argv:
    PASOS.insert(0, "01_preparar_fuente.py")
    extra = {"01_preparar_fuente.py": [sys.argv[sys.argv.index("--fuente") + 1]]}
else:
    extra = {}

t0 = time.time()
for paso in PASOS:
    print(f"\n=== {paso} " + "=" * (60 - len(paso)))
    r = subprocess.run([sys.executable, "-X", "utf8", str(RAIZ / "src" / paso), *extra.get(paso, [])], cwd=RAIZ)
    if r.returncode != 0:
        sys.exit(f"Falló {paso} (código {r.returncode})")
print(f"\nProyecto regenerado en {time.time() - t0:.0f} s")
