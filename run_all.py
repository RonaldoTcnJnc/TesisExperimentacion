#!/usr/bin/env python3
"""Ejecuta de principio a fin la experimentación reproducible en español."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any


# Fija los hilos antes de cargar bibliotecas numéricas para mejorar la repetibilidad.
_MARCADOR_DETERMINISMO = "SIPCOP_DETERMINISTIC_RUN"
if os.environ.get(_MARCADOR_DETERMINISMO) != "1":
    entorno = os.environ.copy()
    entorno.update(
        {
            _MARCADOR_DETERMINISMO: "1",
            "PYTHONHASHSEED": "42",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
    )
    os.execvpe(sys.executable, [sys.executable, *sys.argv], entorno)

import numpy as np
import pandas as pd

from src.configuracion import Configuracion, cargar_configuracion
from src.descarga import ensure_dataset, sha256_file
from src.eda import crear_tablas_eda
from src.espacial import (
    analizar_temporal,
    caracterizar_dbscan,
    contraste_monte_carlo,
    sensibilidad_dbscan,
)
from src.figuras import generar_figuras
from src.incertidumbre import (
    contraste_pareado,
    intervalos_configurados,
)
from src.ingesta import limpiar_y_validar
from src.modelos import ajustar_y_evaluar
from src.panel import construir_panel, crear_etiquetas
from src.predictores import construir_predictores
from src.preparacion import preparar_registros
from src.robustez import analizar_robustez


ROOT = Path(__file__).resolve().parent
REPOSITORIO = ROOT.parents[2]


def _exportar_tabla(tabla: pd.DataFrame, directorio: Path, nombre: str) -> None:
    """Escribe resultados tabulares en CSV y en un fragmento LaTeX sencillo."""
    directorio.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(
        directorio / f"{nombre}.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8g",
    )
    (directorio / f"{nombre}.tex").write_text(
        tabla.to_latex(
            index=False,
            escape=True,
            na_rep="No calculable",
            float_format=lambda valor: f"{valor:.4f}",
        ),
        encoding="utf-8",
    )


def _convertir_json(valor: Any) -> Any:
    """Convierte escalares NumPy y rutas a tipos serializables por JSON."""
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating,)):
        return float(valor)
    if isinstance(valor, (np.bool_,)):
        return bool(valor)
    if isinstance(valor, Path):
        return str(valor)
    if isinstance(valor, dict):
        return {str(clave): _convertir_json(contenido) for clave, contenido in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_convertir_json(contenido) for contenido in valor]
    return valor


def _versiones_paquetes() -> dict[str, str]:
    nombres = (
        "gdown",
        "geopandas",
        "lightgbm",
        "matplotlib",
        "numpy",
        "pandas",
        "pyproj",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "shapely",
    )
    versiones: dict[str, str] = {}
    for nombre in nombres:
        try:
            versiones[nombre] = importlib.metadata.version(nombre)
        except importlib.metadata.PackageNotFoundError:
            versiones[nombre] = "no disponible"
    return versiones


def _revision_git() -> str:
    try:
        resultado = subprocess.run(
            ["git", "-C", str(REPOSITORIO), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "sin-repositorio"
    return resultado.stdout.strip()


def _exportar_resultados(
    salida: Path,
    configuracion: Configuracion,
) -> dict[str, float]:
    """Coordina cada fase y guarda sus datos intermedios sin tocar la fuente."""
    tablas_dir = salida / "tablas"
    figuras_dir = salida / "figuras"
    tablas_dir.mkdir(parents=True)
    figuras_dir.mkdir(parents=True)

    fuente, descargado = ensure_dataset(
        configuracion.raiz,
        configuracion.ruta_csv,
        configuracion.id_drive,
        configuracion.sha256_esperado,
    )
    hash_fuente = sha256_file(fuente)
    if hash_fuente != configuracion.sha256_esperado:
        raise RuntimeError(
            "El archivo de entrada no coincide con el SHA-256 configurado."
        )
    fuente_sin_procesar = pd.read_csv(
        fuente,
        sep=";",
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=True,
    )

    tiempos: dict[str, float] = {}
    inicio_total = time.perf_counter()
    inicio_etapa = time.perf_counter()
    depuracion = limpiar_y_validar(fuente, configuracion)
    tiempos["ingesta_y_validacion"] = time.perf_counter() - inicio_etapa
    _exportar_tabla(depuracion.trazabilidad, tablas_dir, "trazabilidad_filas")
    resumen_exclusiones = (
        depuracion.trazabilidad.groupby(
            ["estado", "motivo_exclusion"],
            dropna=False,
        )
        .size()
        .rename("filas")
        .reset_index()
    )
    _exportar_tabla(resumen_exclusiones, tablas_dir, "resumen_exclusiones")
    (salida / "resumen_ingesta.json").write_text(
        json.dumps(depuracion.resumen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    inicio_etapa = time.perf_counter()
    registros = preparar_registros(depuracion.registros, configuracion)
    panel = construir_panel(registros, configuracion)
    etiquetas = crear_etiquetas(
        panel,
        configuracion.cuantil_etiqueta,
        configuracion.minimo_registros_etiqueta,
    )
    tiempos["preparacion_y_panel"] = time.perf_counter() - inicio_etapa
    _exportar_tabla(panel.conteos, tablas_dir, "panel_conteos")
    _exportar_tabla(etiquetas, tablas_dir, "etiquetas_objetivo")

    inicio_etapa = time.perf_counter()
    tablas_eda = crear_tablas_eda(
        fuente_sin_procesar,
        registros,
        configuracion,
    )
    for nombre, tabla in tablas_eda.items():
        _exportar_tabla(tabla, tablas_dir, nombre)
    tiempos["analisis_exploratorio"] = time.perf_counter() - inicio_etapa

    inicio_etapa = time.perf_counter()
    agrupados, comparacion_hdbscan = caracterizar_dbscan(
        registros,
        configuracion,
    )
    _exportar_tabla(agrupados, tablas_dir, "etiquetas_dbscan_historico")
    _exportar_tabla(comparacion_hdbscan, tablas_dir, "comparacion_hdbscan")
    _exportar_tabla(
        sensibilidad_dbscan(
            registros,
            agrupados["grupo_dbscan"],
            configuracion,
        ),
        tablas_dir,
        "sensibilidad_dbscan",
    )
    tabla_monte_carlo, maximos_simulados, metadatos_monte_carlo = (
        contraste_monte_carlo(registros, agrupados, configuracion)
    )
    _exportar_tabla(tabla_monte_carlo, tablas_dir, "contraste_monte_carlo")
    _exportar_tabla(maximos_simulados, tablas_dir, "maximos_monte_carlo")
    temporal = analizar_temporal(registros, agrupados, configuracion)
    _exportar_tabla(temporal, tablas_dir, "asociacion_temporal_grupos")
    tiempos["caracterizacion_espacial_monte_carlo_y_temporal"] = (
        time.perf_counter() - inicio_etapa
    )

    inicio_etapa = time.perf_counter()
    robustez = analizar_robustez(registros, configuracion)
    for nombre, tabla in robustez.items():
        _exportar_tabla(tabla, tablas_dir, nombre)
    tiempos["analisis_de_robustez"] = time.perf_counter() - inicio_etapa

    inicio_etapa = time.perf_counter()
    predictores = construir_predictores(
        registros,
        panel,
        configuracion,
        incluir_ventana_17=True,
    )
    metricas, predicciones, selecciones, resultado_final = ajustar_y_evaluar(
        predictores,
        configuracion,
    )
    prediccion_17 = resultado_final.pop("predicciones_ventana_17")
    _exportar_tabla(predictores, tablas_dir, "predictores_por_origen")
    _exportar_tabla(metricas, tablas_dir, "metricas_por_pliegue")
    _exportar_tabla(predicciones, tablas_dir, "predicciones_fuera_de_muestra")
    _exportar_tabla(selecciones, tablas_dir, "seleccion_interna_por_pliegue")
    _exportar_tabla(prediccion_17, tablas_dir, "puntuacion_ventana_17")

    bootstrap = intervalos_configurados(predicciones, configuracion)
    pares, wilcoxon_resumen = contraste_pareado(metricas, selecciones)
    _exportar_tabla(bootstrap, tablas_dir, "intervalos_bootstrap_bloques")
    _exportar_tabla(pares, tablas_dir, "diferencias_pai_por_pliegue")
    _exportar_tabla(wilcoxon_resumen, tablas_dir, "contraste_wilcoxon")
    tiempos["prediccion_validacion_bootstrap"] = time.perf_counter() - inicio_etapa

    inicio_figuras = time.perf_counter()
    generar_figuras(
        tablas_eda,
        panel,
        etiquetas,
        agrupados,
        metricas,
        prediccion_17,
        figuras_dir,
    )
    tiempos["figuras"] = time.perf_counter() - inicio_figuras
    tiempos["tiempo_total"] = time.perf_counter() - inicio_total

    manifiesto = {
        "run_id": salida.name,
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "sha256_csv": hash_fuente,
        "csv_descargado_desde_drive": descargado,
        "archivo_configuracion": configuracion.raiz / "config.yaml",
        "semilla": configuracion.semilla,
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "revision_git": _revision_git(),
        "versiones_paquetes": _versiones_paquetes(),
        "parametros_monte_carlo": metadatos_monte_carlo,
        "permutaciones_temporales": configuracion.permutaciones_temporales,
        "resumen_depuracion": depuracion.resumen,
        "seleccion_pronostico_ventana_17": resultado_final,
        "tiempos_segundos": tiempos,
        "observaciones_de_alcance": [
            "El polígono oficial no está configurado; la pertenencia se comprobó "
            "con id_dist y rangos de coordenadas.",
            "El archivo no declara CRS; se supone EPSG:4326 para x/y, sin "
            "confirmación de la entidad.",
            "El pronóstico de ventana 17 es ilustrativo y no tiene observaciones "
            "posteriores para validarlo.",
            "Las sensibilidades por resolución temporal reportan disponibilidad "
            "de ventanas; no sustituyen los siete pliegues quincenales principales.",
        ],
    }
    (salida / "manifiesto.json").write_text(
        json.dumps(
            _convertir_json(manifiesto),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    shutil.copy2(configuracion.raiz / "config.yaml", salida / "config.yaml")
    return tiempos


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta el flujo experimental reproducible de SIPCOP-M."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="Ruta del archivo de configuración YAML.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results",
        help="Directorio base para las salidas de la ejecución.",
    )
    parser.add_argument(
        "--run-id",
        help="Nombre de la ejecución; si se omite, se usa la fecha UTC.",
    )
    argumentos = parser.parse_args()
    configuracion = cargar_configuracion(argumentos.config.resolve())
    run_id = argumentos.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    salida = argumentos.output.expanduser().resolve() / run_id
    if salida.exists():
        raise FileExistsError(f"El directorio de resultados ya existe: {salida}")
    salida.mkdir(parents=True)

    print(f"Identificador de ejecución: {run_id}")
    print(f"Resultados: {salida}")
    tiempos = _exportar_resultados(salida, configuracion)
    print("Ejecución finalizada.")
    for etapa, segundos in tiempos.items():
        print(f"  {etapa}: {segundos:.2f} s")


if __name__ == "__main__":
    main()
