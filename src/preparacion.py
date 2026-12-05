"""Proyección métrica, cuadrícula fija y asignación a ventanas quincenales."""

from __future__ import annotations

from datetime import date

import pandas as pd
from pyproj import Transformer

from src.configuracion import Configuracion


def proyectar_coordenadas(registros: pd.DataFrame) -> pd.DataFrame:
    """Proyecta x/y de EPSG:4326 supuesto a UTM 19S, sin reemplazar x/y."""
    salida = registros.copy()
    transformador = Transformer.from_crs(
        "EPSG:4326", "EPSG:32719", always_xy=True
    )
    este, norte = transformador.transform(
        salida["x"].to_numpy(dtype=float),
        salida["y"].to_numpy(dtype=float),
    )
    salida["este_m"] = este
    salida["norte_m"] = norte
    return salida


def asignar_celdas(
    registros: pd.DataFrame,
    tamano_celda_m: int,
    origen_cuadricula_m: int = 0,
) -> pd.DataFrame:
    """Asigna celdas cuadradas alineadas al origen métrico configurado."""
    if tamano_celda_m <= 0:
        raise ValueError("El tamaño de celda debe ser mayor que cero.")
    salida = registros.copy()
    salida["celda_x"] = (
        (salida["este_m"] - origen_cuadricula_m) // tamano_celda_m
    ).astype("int64")
    salida["celda_y"] = (
        (salida["norte_m"] - origen_cuadricula_m) // tamano_celda_m
    ).astype("int64")
    salida["celda_id"] = (
        salida["celda_x"].astype(str) + ":" + salida["celda_y"].astype(str)
    )
    salida["centro_este_m"] = (
        salida["celda_x"] * tamano_celda_m
        + origen_cuadricula_m
        + tamano_celda_m / 2
    )
    salida["centro_norte_m"] = (
        salida["celda_y"] * tamano_celda_m
        + origen_cuadricula_m
        + tamano_celda_m / 2
    )
    return salida


def agregar_ventanas(
    registros: pd.DataFrame,
    fecha_inicio: date,
    dias_por_ventana: int,
    cantidad_ventanas: int,
) -> pd.DataFrame:
    """Numera ventanas consecutivas desde 1 y excluye fechas fuera del panel."""
    if dias_por_ventana <= 0 or cantidad_ventanas <= 0:
        raise ValueError("La duración y la cantidad de ventanas deben ser positivas.")
    salida = registros.copy()
    desplazamiento = (
        salida["fecha"].dt.normalize() - pd.Timestamp(fecha_inicio)
    ).dt.days
    salida["ventana"] = (desplazamiento // dias_por_ventana + 1).astype("Int64")
    en_panel = salida["ventana"].between(1, cantidad_ventanas)
    return salida.loc[en_panel].copy()


def preparar_registros(
    registros: pd.DataFrame,
    configuracion: Configuracion,
    tamano_celda_m: int | None = None,
) -> pd.DataFrame:
    """Ejecuta la preparación espacial y temporal común a los análisis."""
    tamano = (
        configuracion.tamano_celda_m
        if tamano_celda_m is None
        else tamano_celda_m
    )
    salida = proyectar_coordenadas(registros)
    salida = asignar_celdas(
        salida,
        tamano,
        configuracion.origen_cuadricula_m,
    )
    return agregar_ventanas(
        salida,
        configuracion.fecha_inicio,
        configuracion.dias_por_ventana,
        configuracion.cantidad_ventanas,
    )
