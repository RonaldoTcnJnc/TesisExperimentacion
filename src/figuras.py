"""Gráficos agregados del flujo, guardados en PDF y PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.panel import PanelEspaciotemporal


PALETA = {
    "azul": "#1F5A75",
    "verde": "#2E6B5A",
    "rojo": "#7B1E3A",
    "dorado": "#CC9130",
    "gris": "#74828A",
}


def _guardar(figura: plt.Figure, directorio: Path, nombre: str) -> None:
    directorio.mkdir(parents=True, exist_ok=True)
    figura.savefig(directorio / f"{nombre}.pdf", bbox_inches="tight")
    figura.savefig(directorio / f"{nombre}.png", dpi=180, bbox_inches="tight")
    plt.close(figura)


def generar_figuras(
    tablas_eda: dict[str, pd.DataFrame],
    panel: PanelEspaciotemporal,
    etiquetas: pd.DataFrame,
    agrupados: pd.DataFrame,
    metricas: pd.DataFrame,
    pronostico: pd.DataFrame,
    directorio: Path,
) -> None:
    """Produce figuras descriptivas, de evaluación y del mapa ilustrativo."""
    diario = tablas_eda["serie_diaria"]
    figura, eje = plt.subplots(figsize=(8, 3.8))
    eje.bar(
        diario["fecha"],
        diario["registros"],
        color=PALETA["azul"],
        width=1.0,
        alpha=0.55,
        label="Registros diarios",
    )
    eje.plot(
        diario["fecha"],
        diario["media_movil_7_dias"],
        color=PALETA["rojo"],
        linewidth=1.5,
        label="Media móvil de 7 días",
    )
    eje.set(title="Registros depurados por día", xlabel="Fecha", ylabel="Registros")
    eje.legend(frameon=False)
    eje.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    _guardar(figura, directorio, "01_serie_diaria")

    mensual = tablas_eda["registros_por_mes"]
    figura, eje = plt.subplots(figsize=(6.2, 3.6))
    eje.bar(
        mensual["mes"],
        mensual["registros"],
        color=PALETA["azul"],
        edgecolor=PALETA["verde"],
        linewidth=0.5,
    )
    eje.set(title="Registros depurados por mes", xlabel="Mes", ylabel="Registros")
    eje.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    _guardar(figura, directorio, "02_registros_mensuales")

    matriz = panel.conteos.set_index("celda_id")[list(panel.ventanas)]
    figura, eje = plt.subplots(figsize=(8, 4.5))
    imagen = eje.imshow(
        matriz.to_numpy(),
        aspect="auto",
        interpolation="nearest",
        cmap="YlOrRd",
    )
    eje.set(
        title="Conteos por celda y ventana quincenal",
        xlabel="Ventana",
        ylabel="Celdas de la huella (ordenadas por identificador)",
    )
    eje.set_xticks(
        np.arange(len(panel.ventanas)),
        [str(ventana) for ventana in panel.ventanas],
    )
    figura.colorbar(imagen, ax=eje, label="Registros")
    figura.tight_layout()
    _guardar(figura, directorio, "03_panel_celda_ventana")

    resumen_grupos = (
        agrupados.loc[agrupados["grupo_dbscan"].ge(0)]
        .groupby(["celda_id", "grupo_dbscan"])
        .size()
        .rename("registros_en_grupo")
        .reset_index()
        .sort_values("registros_en_grupo", ascending=False)
        .drop_duplicates("celda_id")
    )
    ubicaciones = panel.celdas.merge(
        resumen_grupos[["celda_id", "grupo_dbscan"]],
        on="celda_id",
        how="left",
    )
    figura, eje = plt.subplots(figsize=(6.5, 5.2))
    ruido = ubicaciones["grupo_dbscan"].isna()
    eje.scatter(
        ubicaciones.loc[ruido, "centro_este_m"],
        ubicaciones.loc[ruido, "centro_norte_m"],
        s=18,
        c=PALETA["gris"],
        alpha=0.55,
        label="Sin grupo",
    )
    grupos = ubicaciones.loc[~ruido]
    if not grupos.empty:
        eje.scatter(
            grupos["centro_este_m"],
            grupos["centro_norte_m"],
            c=grupos["grupo_dbscan"],
            cmap="tab20",
            s=28,
            edgecolors="white",
            linewidths=0.25,
            label="Celda con grupo histórico",
        )
    eje.set(
        title="Grupos históricos agregados a celdas de 400 m",
        xlabel="Este UTM 19S (m)",
        ylabel="Norte UTM 19S (m)",
    )
    eje.set_aspect("equal", adjustable="datalim")
    eje.legend(frameon=False, loc="best")
    eje.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    _guardar(figura, directorio, "04_grupos_agregados")

    resumen_metricas = (
        metricas.groupby("metodo", as_index=False)
        .agg(pai_10=("pai_10", "mean"), ap=("ap", "mean"))
        .sort_values("pai_10", ascending=False)
    )
    figura, eje = plt.subplots(figsize=(7.4, 4.0))
    eje.barh(
        resumen_metricas["metodo"],
        resumen_metricas["pai_10"],
        color=PALETA["azul"],
    )
    eje.invert_yaxis()
    eje.set(
        title="PAI@10 % promedio en los pliegues externos",
        xlabel="PAI@10 %",
        ylabel="Método",
    )
    eje.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    _guardar(figura, directorio, "05_pai_modelos_y_bases")

    mapa = panel.celdas.merge(
        pronostico[["celda_id", "probabilidad_modelo"]],
        on="celda_id",
        how="inner",
        validate="one_to_one",
    )
    figura, eje = plt.subplots(figsize=(6.5, 5.2))
    puntos = eje.scatter(
        mapa["centro_este_m"],
        mapa["centro_norte_m"],
        c=mapa["probabilidad_modelo"],
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        s=35,
        edgecolors="white",
        linewidths=0.25,
    )
    figura.colorbar(puntos, ax=eje, label="Puntuación del modelo (0--1)")
    eje.set(
        title="Puntuación ilustrativa para la ventana 17",
        xlabel="Este UTM 19S (m)",
        ylabel="Norte UTM 19S (m)",
    )
    eje.text(
        0.01,
        0.01,
        "Sin validación posterior; no representa riesgo individual ni causalidad.",
        transform=eje.transAxes,
        fontsize=7,
        color=PALETA["rojo"],
    )
    eje.set_aspect("equal", adjustable="datalim")
    eje.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    _guardar(figura, directorio, "06_puntuacion_ventana_17")

    prevalencia = (
        etiquetas.groupby("ventana_objetivo")["positiva"]
        .mean()
        .rename("prevalencia")
    )
    figura, eje = plt.subplots(figsize=(6.2, 3.6))
    eje.plot(
        prevalencia.index,
        prevalencia.values,
        marker="o",
        color=PALETA["verde"],
    )
    eje.set(
        title="Prevalencia de la etiqueta futura por ventana",
        xlabel="Ventana objetivo",
        ylabel="Proporción de celdas positivas",
    )
    eje.set_xticks(list(prevalencia.index))
    eje.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    _guardar(figura, directorio, "07_prevalencia_objetivo")
