"""Pone el alias "produccion" en una version de "ecobici-salidas". Desde la
carpeta proyecto:

    python -m servicio.promover 2
"""

import logging
import sys

from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "ecobici-salidas"
ALIAS = "produccion"

version = sys.argv[1]
cliente = MlflowClient()

cliente.set_registered_model_alias(NOMBRE, ALIAS, version)

actual = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
print(f"{NOMBRE}@{ALIAS} es ahora la version {actual.version} (corrida {actual.run_id[:12]})")
