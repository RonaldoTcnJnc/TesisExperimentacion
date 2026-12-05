"""Construcción del panel completo celda--ventana y la respuesta futura."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.configuracion import Configuracion


@dataclass(frozen=True, slots=True)
class PanelEspaciotemporal:
    """Conteos con ceros explícitos y huella espacial fijada al inicio."""

    conteos: pd.DataFrame
    celdas: pd.DataFrame
    ventanas: tuple[int, ...]


def construir_panel(
    registros: pd.DataFrame,
    configuracion: Configuracion,
) -> PanelEspaciotemporal:
    """Fija celdas activas en las ventanas 1--9 y completa las 16 ventanas."""
    ventanas = tuple(range(1, configuracion.cantidad_ventanas + 1))
    iniciales = tuple(range(1, configuracion.ventanas_huella + 1))
    if not set(iniciales).issubset(ventanas):
        raise ValueError("Las ventanas para fijar la huella no caben en el panel.")

    celdas = (
        registros.groupby("celda_id", as_index=False)
        .agg(
            celda_x=("celda_x", "first"),
            celda_y=("celda_y", "first"),
            centro_este_m=("centro_este_m", "first"),
            centro_norte_m=("centro_norte_m", "first"),
        )
    )
    agregados = (
        registros.groupby(["celda_id", "ventana"])
        .size()
        .unstack("ventana", fill_value=0)
        .reindex(columns=ventanas, fill_value=0)
    )
    activos_iniciales = agregados.loc[:, iniciales].sum(axis=1).gt(0)
    ids_huella = agregados.index[activos_iniciales]
    if len(ids_huella) == 0:
        raise ValueError("No hay celdas activas en las ventanas iniciales.")

    conteos = (
        agregados.reindex(ids_huella, fill_value=0)
        .astype("int64")
        .rename_axis("celda_id")
        .reset_index()
    )
    celdas_huella = celdas.loc[celdas["celda_id"].isin(ids_huella)].copy()
    celdas_huella = celdas_huella.sort_values("celda_id").reset_index(drop=True)
    conteos = conteos.merge(celdas_huella, on="celda_id", how="left", validate="one_to_one")
    conteos = conteos[
        ["celda_id", "celda_x", "celda_y", "centro_este_m", "centro_norte_m", *ventanas]
    ]

    return PanelEspaciotemporal(
        conteos=conteos,
        celdas=celdas_huella,
        ventanas=ventanas,
    )


def crear_etiquetas(
    panel: PanelEspaciotemporal,
    cuantil: float = 0.90,
    minimo_registros: int = 2,
) -> pd.DataFrame:
    """Marca celdas que alcanzan el cuantil de conteos activos, con mínimo n."""
    if not 0 < cuantil < 1:
        raise ValueError("El cuantil debe estar estrictamente entre 0 y 1.")
    if minimo_registros < 1:
        raise ValueError("El mínimo de registros debe ser positivo.")

    filas: list[pd.DataFrame] = []
    for ventana in panel.ventanas:
        conteos = panel.conteos[ventana]
        activos = conteos.loc[conteos.gt(0)]
        umbral = float(activos.quantile(cuantil)) if not activos.empty else float("nan")
        fila = panel.conteos[["celda_id", "celda_x", "celda_y"]].copy()
        fila["ventana_objetivo"] = ventana
        fila["conteo_objetivo"] = conteos.to_numpy()
        fila["umbral_cuantil"] = umbral
        fila["positiva"] = (
            conteos.ge(minimo_registros) & conteos.ge(umbral)
            if pd.notna(umbral)
            else False
        )
        fila["positiva"] = fila["positiva"].astype(bool)
        filas.append(fila)
    return pd.concat(filas, ignore_index=True)
