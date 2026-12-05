"""Lectura, validación, depuración y trazabilidad fila a fila del CSV."""

from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import TypeAlias

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from src.configuracion import Configuracion


COLUMNAS_ORIGINALES: tuple[str, ...] = (
    "origen",
    "naturalezadelpersonal",
    "generico",
    "especifico",
    "lugarocurrencia",
    "resultadoocurrencia",
    "consecuencia",
    "formapatrullaje",
    "turno",
    "medioutilizado",
    "tipovia",
    "direccion",
    "estado",
    "id_dist",
    "fechaalerta",
    "modalidad",
    "estadoocurrencia",
    "x",
    "y",
)

MESES: dict[str, int] = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

ValorResumen: TypeAlias = int | float | str | bool


@dataclass(frozen=True, slots=True)
class ResultadoDepuracion:
    """Datos válidos, bitácora sin domicilios y cifras de control."""

    registros: pd.DataFrame
    trazabilidad: pd.DataFrame
    resumen: dict[str, ValorResumen]


def parsear_fecha(valor: object) -> pd.Timestamp | None:
    """Interpreta fechas como «agosto 23, 2025» sin depender del idioma del SO."""
    if not isinstance(valor, str):
        return None
    coincidencia = re.fullmatch(
        r"\s*([A-Za-záéíóúÁÉÍÓÚñÑ]+)\s+(\d{1,2}),?\s+(\d{4})\s*",
        valor,
    )
    if coincidencia is None:
        return None
    mes = MESES.get(coincidencia.group(1).casefold())
    if mes is None:
        return None
    try:
        return pd.Timestamp(
            year=int(coincidencia.group(3)),
            month=mes,
            day=int(coincidencia.group(2)),
        )
    except ValueError:
        return None


def _leer_poligono(configuracion: Configuracion) -> BaseGeometry | None:
    """Carga el polígono en coordenadas geográficas cuando se proporcionó."""
    ruta = configuracion.poligono_distrital
    if ruta is None:
        return None
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el polígono distrital: {ruta}")
    poligonos = gpd.read_file(ruta)
    if poligonos.crs is None:
        raise ValueError("El archivo del polígono no declara su sistema de referencia.")
    geometria = poligonos.to_crs("EPSG:4326").geometry.union_all()
    if geometria.is_empty:
        raise ValueError("El archivo del polígono distrital no contiene geometría.")
    return geometria


def limpiar_y_validar(
    ruta_csv: Path,
    configuracion: Configuracion,
) -> ResultadoDepuracion:
    """Valida cada registro y conserva el motivo de cualquier exclusión."""
    if not ruta_csv.is_file():
        raise FileNotFoundError(f"No se encontró el CSV de entrada: {ruta_csv}")

    originales = pd.read_csv(
        ruta_csv,
        sep=";",
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=True,
    )
    faltantes = sorted(set(COLUMNAS_ORIGINALES) - set(originales.columns))
    if faltantes:
        raise ValueError(
            "El CSV no contiene todas las columnas esperadas: "
            + ", ".join(faltantes)
        )

    datos = originales.loc[:, COLUMNAS_ORIGINALES].copy()
    datos.insert(0, "fila_fuente", range(1, len(datos) + 1))
    datos["fecha"] = datos["fechaalerta"].map(parsear_fecha)
    datos["x"] = pd.to_numeric(
        datos["x"].str.replace(",", ".", regex=False), errors="coerce"
    )
    datos["y"] = pd.to_numeric(
        datos["y"].str.replace(",", ".", regex=False), errors="coerce"
    )
    cuantizacion_longitud = (
        (datos["x"] * 1000) - (datos["x"] * 1000).round()
    ).abs().le(1e-6)
    cuantizacion_latitud = (
        (datos["y"] * 1000) - (datos["y"] * 1000).round()
    ).abs().le(1e-6)
    coordenadas_cuantizadas = (
        cuantizacion_longitud & cuantizacion_latitud
    ).fillna(False)

    # Se marca esta clave en el CSV original antes de retirar copias exactas.
    # Así se puede informar el total de candidatos y el remanente en el análisis.
    clave_casi_duplicado = ["fecha", "turno", "x", "y"]
    casi_duplicado = datos.duplicated(
        subset=clave_casi_duplicado, keep="first"
    )
    duplicado_exacto = originales.duplicated(
        subset=list(COLUMNAS_ORIGINALES), keep="first"
    )

    trazabilidad = pd.DataFrame(
        {
            "fila_fuente": datos["fila_fuente"],
            "duplicado_exacto": duplicado_exacto.astype(bool),
            "casi_duplicado_candidato": casi_duplicado.astype(bool),
            "estado": "incluido",
            "motivo_exclusion": "",
        }
    )

    def excluir(mask: pd.Series, motivo: str) -> None:
        pendientes = mask.fillna(False) & trazabilidad["estado"].eq("incluido")
        trazabilidad.loc[pendientes, "estado"] = "excluido"
        trazabilidad.loc[pendientes, "motivo_exclusion"] = motivo

    excluir(duplicado_exacto, "duplicado exacto en los 19 campos")
    excluir(datos["fecha"].isna(), "fecha inválida o no interpretable")
    excluir(
        datos["turno"].isna() | datos["especifico"].isna(),
        "faltan campos analíticos requeridos",
    )
    excluir(datos["x"].isna() | datos["y"].isna(), "coordenadas inválidas")
    excluir(
        ~datos["x"].between(-180, 180) | ~datos["y"].between(-90, 90),
        "coordenadas fuera de rango geográfico",
    )

    id_normalizado = (
        datos["id_dist"].fillna("").str.strip().str.replace(r"\.0$", "", regex=True)
    )
    id_normalizado = id_normalizado.str.zfill(6)
    excluir(
        id_normalizado.ne(configuracion.distrito_id),
        "código distrital distinto del esperado",
    )

    fecha_inicio = pd.Timestamp(configuracion.fecha_inicio)
    fecha_fin = pd.Timestamp(configuracion.fecha_fin_panel)
    excluir(
        datos["fecha"].lt(fecha_inicio) | datos["fecha"].gt(fecha_fin),
        "fecha fuera de las 16 ventanas del panel",
    )

    poligono = _leer_poligono(configuracion)
    verificacion_geografica = poligono is not None
    if poligono is not None:
        coordenadas_validas = datos["x"].notna() & datos["y"].notna()
        dentro = pd.Series(False, index=datos.index)
        dentro.loc[coordenadas_validas] = [
            poligono.covers(Point(float(longitud), float(latitud)))
            for longitud, latitud in zip(
                datos.loc[coordenadas_validas, "x"],
                datos.loc[coordenadas_validas, "y"],
                strict=True,
            )
        ]
        excluir(~dentro, "coordenada fuera del polígono distrital")

    incluidos = trazabilidad["estado"].eq("incluido")
    datos_limpios = datos.loc[incluidos].copy()
    datos_limpios["id_dist"] = id_normalizado.loc[incluidos]
    datos_limpios["casi_duplicado_candidato"] = casi_duplicado.loc[incluidos]

    resumen: dict[str, ValorResumen] = {
        "filas_originales": int(len(originales)),
        "duplicados_exactos_excluidos": int(duplicado_exacto.sum()),
        "casi_duplicados_candidatos_csv_original": int(casi_duplicado.sum()),
        "casi_duplicados_candidatos_conservados": int(
            datos_limpios["casi_duplicado_candidato"].sum()
        ),
        "filas_con_coordenadas_cuantizadas_a_0_001_grados": int(
            coordenadas_cuantizadas.sum()
        ),
        "filas_finales": int(len(datos_limpios)),
        "poligono_distrital_verificado": verificacion_geografica,
        "pertenencia_distrital_por": (
            "polígono oficial" if verificacion_geografica else "campo id_dist"
        ),
    }

    return ResultadoDepuracion(
        registros=datos_limpios.reset_index(drop=True),
        trazabilidad=trazabilidad,
        resumen=resumen,
    )
