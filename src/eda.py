"""Tablas exploratorias para describir la fuente sin exportar domicilios."""

from __future__ import annotations

import pandas as pd

from src.configuracion import Configuracion


def crear_tablas_eda(
    fuente: pd.DataFrame,
    registros: pd.DataFrame,
    configuracion: Configuracion,
) -> dict[str, pd.DataFrame]:
    """Calcula calidad, distribución temporal y categorías principales."""
    columnas = [
        {
            "variable": nombre,
            "faltantes": int(fuente[nombre].isna().sum()),
            "porcentaje_faltante": float(fuente[nombre].isna().mean() * 100),
            "valores_distintos": int(fuente[nombre].nunique(dropna=True)),
            "constante": bool(fuente[nombre].nunique(dropna=True) <= 1),
        }
        for nombre in fuente.columns
    ]
    fechas = pd.date_range(
        configuracion.fecha_inicio,
        configuracion.fecha_fin_fuente,
        freq="D",
    )
    diario = (
        registros.groupby(registros["fecha"].dt.normalize())
        .size()
        .reindex(fechas, fill_value=0)
        .rename_axis("fecha")
        .rename("registros")
        .reset_index()
    )
    diario["media_movil_7_dias"] = diario["registros"].rolling(7, min_periods=1).mean()
    mensual = (
        registros.assign(mes=registros["fecha"].dt.to_period("M").astype(str))
        .groupby("mes")
        .size()
        .rename("registros")
        .reset_index()
    )

    categorias: dict[str, pd.DataFrame] = {}
    for columna in (
        "especifico",
        "turno",
        "origen",
        "modalidad",
        "consecuencia",
        "formapatrullaje",
    ):
        tabla = (
            registros[columna]
            .fillna("SIN DATO")
            .value_counts(dropna=False)
            .rename_axis("categoria")
            .rename("registros")
            .reset_index()
        )
        tabla["porcentaje"] = tabla["registros"] / len(registros) * 100
        categorias[columna] = tabla

    celdas_frecuentes = (
        registros.groupby(
            ["celda_id", "centro_este_m", "centro_norte_m"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "registros"})
        .sort_values("registros", ascending=False)
    )
    resumen = pd.DataFrame(
        [
            {"indicador": "filas_fuente", "valor": len(fuente)},
            {"indicador": "registros_analizables", "valor": len(registros)},
            {
                "indicador": "celdas_400m_distintas",
                "valor": int(registros["celda_id"].nunique()),
            },
            {
                "indicador": "ubicaciones_distintas",
                "valor": int(registros[["x", "y"]].drop_duplicates().shape[0]),
            },
            {
                "indicador": "fecha_minima",
                "valor": registros["fecha"].min().date().isoformat(),
            },
            {
                "indicador": "fecha_maxima",
                "valor": registros["fecha"].max().date().isoformat(),
            },
            {
                "indicador": "dias_sin_registro_en_fuente",
                "valor": int((diario["registros"] == 0).sum()),
            },
        ]
    )
    return {
        "calidad_columnas": pd.DataFrame(columnas),
        "serie_diaria": diario,
        "registros_por_mes": mensual,
        "resumen": resumen,
        "celdas_mas_frecuentes": celdas_frecuentes.head(20),
        **{f"categorias_{nombre}": tabla for nombre, tabla in categorias.items()},
    }
