"""Intervalos espaciales por bloques y comparación pareada entre pliegues."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.configuracion import Configuracion


METRICAS_BOOTSTRAP: tuple[str, ...] = (
    "pai_10",
    "pai_20",
    "tasa_aciertos_10",
    "ap",
    "brier",
)


@dataclass(frozen=True, slots=True)
class DatosPliegueBootstrap:
    """Arreglos ordenados por celda para remuestrear sin recalcular tablas."""

    identificadores: np.ndarray
    indices_por_bloque: list[np.ndarray]
    objetivos: dict[str, np.ndarray]
    puntuaciones: dict[str, np.ndarray]
    probabilidades: dict[str, np.ndarray]


def _metricas_bootstrap_rapidas(
    objetivos: np.ndarray,
    puntuaciones: np.ndarray,
    probabilidades: np.ndarray,
    identificadores: np.ndarray,
) -> dict[str, float]:
    """Calcula métricas con arreglos para evitar construir tablas por réplica."""
    cantidad = len(objetivos)
    positivos = int(objetivos.sum())
    orden = np.lexsort((identificadores, -puntuaciones))
    metricas: dict[str, float] = {
        "brier": float(np.mean((objetivos - probabilidades) ** 2))
    }

    for porcentaje in (0.10, 0.20):
        seleccion = max(1, int(np.ceil(cantidad * porcentaje)))
        aciertos = int(objetivos[orden[:seleccion]].sum())
        nombre = int(porcentaje * 100)
        if positivos == 0:
            metricas[f"tasa_aciertos_{nombre}"] = float("nan")
            metricas[f"pai_{nombre}"] = float("nan")
        else:
            tasa = aciertos / positivos
            metricas[f"tasa_aciertos_{nombre}"] = float(tasa)
            metricas[f"pai_{nombre}"] = float(tasa / (seleccion / cantidad))

    if positivos == 0:
        metricas["ap"] = float("nan")
    else:
        orden_ap = np.argsort(-puntuaciones, kind="mergesort")
        puntajes_ordenados = puntuaciones[orden_ap]
        positivos_ordenados = objetivos[orden_ap]
        acumulados = np.cumsum(positivos_ordenados)
        finales_umbral = np.flatnonzero(
            np.r_[puntajes_ordenados[:-1] != puntajes_ordenados[1:], True]
        )
        precision = acumulados[finales_umbral] / (finales_umbral + 1)
        recuperacion = acumulados[finales_umbral] / positivos
        recuperacion_previa = np.r_[0.0, recuperacion[:-1]]
        metricas["ap"] = float(
            np.sum((recuperacion - recuperacion_previa) * precision)
        )
    return metricas


def bootstrap_bloques(
    predicciones: pd.DataFrame,
    lados: tuple[int, ...],
    replicas: int,
    semilla: int,
) -> pd.DataFrame:
    """Remuestrea bloques espaciales y comparte cada muestra entre métodos."""
    rng = np.random.default_rng(semilla)
    metodos = sorted(predicciones["metodo"].unique().tolist())
    distribuciones: dict[
        tuple[str, str, int, str],
        list[float],
    ] = {}

    for lado in lados:
        por_pliegue: dict[int, DatosPliegueBootstrap] = {}
        for pliegue, datos in predicciones.groupby("pliegue"):
            grupos = (
                datos[["celda_id", "celda_x", "celda_y"]]
                .drop_duplicates()
                .sort_values("celda_id")
                .reset_index(drop=True)
            )
            grupos["bloque_x"] = np.floor_divide(grupos["celda_x"], lado)
            grupos["bloque_y"] = np.floor_divide(grupos["celda_y"], lado)
            grupos["bloque"] = (
                grupos["bloque_x"].astype(str) + ":" + grupos["bloque_y"].astype(str)
            )
            identificadores = grupos["celda_id"].astype(str).to_numpy()
            indices_por_bloque = [
                grupo.index.to_numpy(dtype=int)
                for _, grupo in grupos.groupby("bloque", sort=True)
            ]
            objetivos_por_metodo: dict[str, np.ndarray] = {}
            puntuaciones_por_metodo: dict[str, np.ndarray] = {}
            probabilidades_por_metodo: dict[str, np.ndarray] = {}
            objetivos_referencia: np.ndarray | None = None
            for metodo in metodos:
                filas = (
                    datos.loc[datos["metodo"].eq(metodo)]
                    .set_index("celda_id")
                    .reindex(identificadores)
                )
                if filas["objetivo"].isna().any():
                    raise ValueError(
                        f"El método {metodo} no contiene todas las celdas "
                        f"del pliegue {pliegue}."
                    )
                objetivos_por_metodo[metodo] = filas["objetivo"].to_numpy(
                    dtype=int
                )
                if objetivos_referencia is None:
                    objetivos_referencia = objetivos_por_metodo[metodo]
                elif not np.array_equal(
                    objetivos_referencia,
                    objetivos_por_metodo[metodo],
                ):
                    raise ValueError(
                        f"Las etiquetas del pliegue {pliegue} no coinciden "
                        "entre métodos."
                    )
                puntuaciones_por_metodo[metodo] = filas["puntuacion"].to_numpy(
                    dtype=float
                )
                probabilidades_por_metodo[metodo] = filas[
                    "probabilidad"
                ].to_numpy(dtype=float)
            por_pliegue[int(pliegue)] = DatosPliegueBootstrap(
                identificadores=identificadores,
                indices_por_bloque=indices_por_bloque,
                objetivos=objetivos_por_metodo,
                puntuaciones=puntuaciones_por_metodo,
                probabilidades=probabilidades_por_metodo,
            )

        for _ in range(replicas):
            valores_agregados: dict[tuple[str, str], list[float]] = {}
            for pliegue, datos_pliegue in por_pliegue.items():
                bloques = datos_pliegue.indices_por_bloque
                seleccionados = rng.integers(0, len(bloques), size=len(bloques))
                indices = np.concatenate([bloques[indice] for indice in seleccionados])
                for metodo in metodos:
                    objetivos = datos_pliegue.objetivos[metodo][indices]
                    metricas = _metricas_bootstrap_rapidas(
                        objetivos,
                        datos_pliegue.puntuaciones[metodo][indices],
                        datos_pliegue.probabilidades[metodo][indices],
                        datos_pliegue.identificadores[indices],
                    )
                    for metrica in METRICAS_BOOTSTRAP:
                        valor = metricas[metrica]
                        if np.isfinite(valor):
                            valores_agregados.setdefault((metodo, metrica), []).append(
                                valor
                            )
                            distribuciones.setdefault(
                                (str(pliegue), metodo, lado, metrica), []
                            ).append(valor)

            # Agregado macro: primero se calcula cada ventana, luego se promedian
            # ventanas; no se mezclan las etiquetas de pliegues distintos.
            for metodo in metodos:
                for metrica in METRICAS_BOOTSTRAP:
                    valores = valores_agregados.get((metodo, metrica), [])
                    if valores:
                        distribuciones.setdefault(
                            ("agregado", metodo, lado, metrica), []
                        ).append(float(np.mean(valores)))

    filas_resumen = [
        {
            "pliegue": pliegue,
            "metodo": metodo,
            "lado_bloque_celdas": lado,
            "metrica": metrica,
            "replicas_validas": len(valores),
            "limite_inferior": float(np.quantile(valores, 0.025)),
            "mediana": float(np.median(valores)),
            "limite_superior": float(np.quantile(valores, 0.975)),
        }
        for (pliegue, metodo, lado, metrica), valores in distribuciones.items()
    ]
    return pd.DataFrame(filas_resumen).sort_values(
        ["pliegue", "metodo", "lado_bloque_celdas", "metrica"]
    )


def contraste_pareado(
    metricas: pd.DataFrame,
    selecciones: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contrasta PAI@10 de las elecciones internas con Wilcoxon pareado."""
    seleccionadas: list[dict[str, int | float | str]] = []
    for fila in selecciones.itertuples(index=False):
        metrica_modelo = metricas.loc[
            metricas["pliegue"].eq(fila.pliegue)
            & metricas["metodo"].eq(fila.modelo_seleccionado)
        ]
        metrica_base = metricas.loc[
            metricas["pliegue"].eq(fila.pliegue)
            & metricas["metodo"].eq(fila.linea_base_seleccionada)
        ]
        if len(metrica_modelo) != 1 or len(metrica_base) != 1:
            raise ValueError(
                f"No se encontraron las dos métricas seleccionadas del pliegue "
                f"{fila.pliegue}."
            )
        seleccionadas.append(
            {
                "pliegue": int(fila.pliegue),
                "ventana_prueba": int(fila.ventana_prueba),
                "modelo": str(fila.modelo_seleccionado),
                "linea_base": str(fila.linea_base_seleccionada),
                "pai_10_modelo": float(metrica_modelo.iloc[0]["pai_10"]),
                "pai_10_linea_base": float(metrica_base.iloc[0]["pai_10"]),
                "diferencia_pai_10": float(
                    metrica_modelo.iloc[0]["pai_10"]
                    - metrica_base.iloc[0]["pai_10"]
                ),
            }
        )
    pares = pd.DataFrame(seleccionadas)
    diferencias = pares["diferencia_pai_10"].to_numpy(dtype=float)
    if len(diferencias) < 2:
        raise ValueError("Wilcoxon requiere al menos dos pliegues pareados.")
    if not np.isfinite(diferencias).all():
        estadistico = float("nan")
        valor_p = float("nan")
        estado = "no calculable: algún pliegue no tiene PAI definido"
    else:
        try:
            resultado = wilcoxon(
                pares["pai_10_modelo"],
                pares["pai_10_linea_base"],
                zero_method="wilcox",
                alternative="two-sided",
            )
            estadistico = float(resultado.statistic)
            valor_p = float(resultado.pvalue)
            estado = "calculado"
        except ValueError as exc:
            estadistico = float("nan")
            valor_p = float("nan")
            estado = f"no calculable: {exc}"

    resumen = pd.DataFrame(
        [
            {
                "n_pliegues": len(pares),
                "estadistico_wilcoxon": estadistico,
                "p_valor": valor_p,
                "mediana_diferencia_pai_10": float(np.median(diferencias)),
                "pliegues_modelo_superior": int(np.sum(diferencias > 0)),
                "pliegues_iguales": int(np.sum(diferencias == 0)),
                "pliegues_linea_base_superior": int(np.sum(diferencias < 0)),
                "estado": estado,
                "interpretacion": (
                    "Contraste exploratorio; siete pliegues no garantizan "
                    "generalización a otros periodos."
                ),
            }
        ]
    )
    return pares, resumen


def intervalos_configurados(
    predicciones: pd.DataFrame,
    configuracion: Configuracion,
) -> pd.DataFrame:
    """Aplica bootstrap con los tamaños de bloque del YAML."""
    return bootstrap_bloques(
        predicciones,
        (
            configuracion.bootstrap_lado_celdas,
            *configuracion.bootstrap_lados_sensibilidad,
        ),
        configuracion.bootstrap_replicas,
        configuracion.semilla,
    )
