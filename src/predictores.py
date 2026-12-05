"""Variables históricas y puntuaciones de referencia sin información futura."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.cluster import DBSCAN

from src.configuracion import Configuracion
from src.panel import PanelEspaciotemporal, crear_etiquetas


RADIO_TIERRA_M = 6_371_000.0


def _texto_normalizado(serie: pd.Series) -> pd.Series:
    return serie.fillna("").astype("string").str.strip().str.upper()


def _factor_scott(puntos: np.ndarray) -> float:
    """Calcula el factor de Scott y comunica claramente los datos insuficientes."""
    if puntos.ndim != 2 or puntos.shape[0] != 2 or puntos.shape[1] < 3:
        raise ValueError("KDE requiere al menos tres ubicaciones bidimensionales.")
    try:
        return float(gaussian_kde(puntos, bw_method="scott").factor)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "No se pudo estimar el ancho de banda KDE: las coordenadas "
            "no tienen covarianza bidimensional suficiente."
        ) from exc


def _caracteristicas_dbscan(
    historia: pd.DataFrame,
    centros: np.ndarray,
    ids_celda: list[str],
    configuracion: Configuracion,
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Ajusta DBSCAN solo con el pasado y resume los grupos por celda."""
    if len(historia) < configuracion.dbscan_min_pts:
        etiquetas = np.full(len(historia), -1, dtype=int)
    else:
        etiquetas = DBSCAN(
            eps=configuracion.dbscan_eps_m / RADIO_TIERRA_M,
            min_samples=configuracion.dbscan_min_pts,
            metric="haversine",
            n_jobs=1,
        ).fit_predict(
            np.radians(historia[["y", "x"]].to_numpy(dtype=float))
        )

    filas = historia[["celda_id"]].copy()
    filas["etiqueta_dbscan"] = etiquetas
    pertenecientes = filas.loc[filas["etiqueta_dbscan"].ge(0)]
    conteos_celda: dict[str, dict[int, int]] = {}
    if not pertenecientes.empty:
        conteos_celda = {
            str(celda): grupo["etiqueta_dbscan"].value_counts().to_dict()
            for celda, grupo in pertenecientes.groupby("celda_id")
        }

    grupos: list[tuple[int, int, float, float]] = []
    for etiqueta in sorted(set(etiquetas) - {-1}):
        mascara = etiquetas == etiqueta
        coordenadas = historia.loc[mascara, ["este_m", "norte_m"]].to_numpy(
            dtype=float
        )
        grupos.append(
            (
                int(etiqueta),
                int(mascara.sum()),
                float(coordenadas[:, 0].mean()),
                float(coordenadas[:, 1].mean()),
            )
        )

    resultado: dict[str, dict[str, float]] = {}
    if grupos:
        grupos_array = np.asarray([grupo[1:] for grupo in grupos], dtype=float)
        tamanos = grupos_array[:, 0]
        centroides = grupos_array[:, 1:3]
        distancias = np.linalg.norm(
            centros[:, np.newaxis, :] - centroides[np.newaxis, :, :], axis=2
        )
        grupo_cercano = distancias.argmin(axis=1)
        for indice, celda_id in enumerate(ids_celda):
            resultado[celda_id] = {
                "dbscan_pertenece": float(celda_id in conteos_celda),
                "dbscan_distancia_m": float(distancias[indice, grupo_cercano[indice]]),
                "dbscan_tamano_grupo_cercano": float(tamanos[grupo_cercano[indice]]),
            }
    return resultado, etiquetas


def construir_predictores(
    registros: pd.DataFrame,
    panel: PanelEspaciotemporal,
    configuracion: Configuracion,
    incluir_ventana_17: bool = False,
) -> pd.DataFrame:
    """Construye filas de entrenamiento por origen usando únicamente su pasado."""
    celdas = panel.celdas.sort_values("celda_id").reset_index(drop=True)
    ids_celda = celdas["celda_id"].astype(str).tolist()
    coordenadas_celda = celdas[["centro_este_m", "centro_norte_m"]].to_numpy(
        dtype=float
    )
    origenes = sorted(
        valor
        for valor in _texto_normalizado(registros["origen"]).unique().tolist()
        if valor
    )
    etiquetas_objetivo = crear_etiquetas(
        panel,
        configuracion.cuantil_etiqueta,
        configuracion.minimo_registros_etiqueta,
    )
    respuesta = {
        (int(fila.ventana_objetivo), str(fila.celda_id)): int(fila.positiva)
        for fila in etiquetas_objetivo.itertuples(index=False)
    }
    primera_ventana = min(panel.ventanas)
    ultima_ventana = max(panel.ventanas)

    iniciales = registros.loc[
        registros["ventana"].between(primera_ventana, configuracion.ventanas_huella),
        ["este_m", "norte_m"],
    ].to_numpy(dtype=float)
    factor_scott_fijo = _factor_scott(iniciales.T)
    resultados: list[pd.DataFrame] = []
    ultimo_origen = ultima_ventana if incluir_ventana_17 else ultima_ventana - 1

    for origen in range(3, ultimo_origen + 1):
        historia = registros.loc[registros["ventana"].le(origen)].copy()
        actual = registros.loc[registros["ventana"].eq(origen)]
        if historia.empty or actual.empty:
            raise ValueError(f"No hay registros históricos para el origen {origen}.")

        mapa_conteos: dict[int, dict[tuple[int, int], int]] = {}
        for ventana in range(primera_ventana, origen + 1):
            registros_ventana = registros.loc[
                registros["ventana"].eq(ventana)
            ]
            conteo_ventana = registros_ventana.groupby(
                ["celda_x", "celda_y"]
            ).size()
            mapa_conteos[ventana] = {
                (int(celda_x), int(celda_y)): int(conteo)
                for (celda_x, celda_y), conteo in conteo_ventana.items()
            }

        conteos_actuales = mapa_conteos[origen]
        suma_vecinos: dict[str, int] = {}
        for fila in celdas.itertuples(index=False):
            vecinos = (
                (int(fila.celda_x) + dx, int(fila.celda_y) + dy)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (dx, dy) != (0, 0)
            )
            suma_vecinos[str(fila.celda_id)] = sum(
                conteos_actuales.get(vecino, 0) for vecino in vecinos
            )

        conteos_vecinos_historia: list[dict[str, int]] = []
        for ventana in range(max(primera_ventana, origen - 2), origen + 1):
            conteos_vecinos_historia.append(
                {
                    str(fila.celda_id): sum(
                        mapa_conteos[ventana].get(
                            (int(fila.celda_x) + dx, int(fila.celda_y) + dy),
                            0,
                        )
                        for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1)
                        if (dx, dy) != (0, 0)
                    )
                    for fila in celdas.itertuples(index=False)
                }
            )

        contexto = actual
        origen_actual = _texto_normalizado(contexto["origen"])
        origen_ciudadano = {
            valor.upper() for valor in configuracion.origenes_ciudadanos
        }
        proporcion_ciudadana = float(origen_actual.isin(origen_ciudadano).mean())
        turno_noche = float(
            _texto_normalizado(contexto["turno"]).eq("NOCHE").mean()
        )
        patrimonio = float(
            _texto_normalizado(contexto["especifico"])
            .str.contains("PATRIMONIO", regex=False)
            .mean()
        )
        total_distrito = int(len(contexto))
        proporciones_origen = {
            categoria: float(origen_actual.eq(categoria).mean())
            for categoria in origenes
        }

        historial_xy = historia[["este_m", "norte_m"]].to_numpy(dtype=float).T
        ancho_banda = (
            factor_scott_fijo
            if origen >= configuracion.ventanas_huella
            else _factor_scott(historial_xy)
        )
        kde = gaussian_kde(historial_xy, bw_method=ancho_banda)
        puntuacion_kde = kde(coordenadas_celda.T)

        dbscan_por_celda, etiquetas_dbscan = _caracteristicas_dbscan(
            historia,
            coordenadas_celda,
            ids_celda,
            configuracion,
        )
        # La pertenencia por celda se calcula de las etiquetas históricas,
        # separada de la distancia al centroide más próximo.
        pertenecen: dict[str, list[int]] = {}
        for celda_id, etiqueta in zip(
            historia["celda_id"].astype(str),
            etiquetas_dbscan,
            strict=True,
        ):
            if etiqueta >= 0:
                pertenecen.setdefault(celda_id, []).append(int(etiqueta))

        caracteristicas: list[dict[str, float | int | str]] = []
        for indice, fila in enumerate(celdas.itertuples(index=False)):
            celda_id = str(fila.celda_id)
            valores_historia = [
                mapa_conteos[ventana].get(
                    (int(fila.celda_x), int(fila.celda_y)), 0
                )
                for ventana in range(max(primera_ventana, origen - 2), origen + 1)
            ]
            acumulado = sum(
                mapa_conteos[ventana].get(
                    (int(fila.celda_x), int(fila.celda_y)), 0
                )
                for ventana in range(primera_ventana, origen + 1)
            )
            vecindad = [
                conteo.get(celda_id, 0) for conteo in conteos_vecinos_historia
            ]
            grupos_celda = pertenecen.get(celda_id, [])
            dbscan_base = dbscan_por_celda.get(
                celda_id,
                {
                    "dbscan_pertenece": 0.0,
                    "dbscan_distancia_m": float("nan"),
                    "dbscan_tamano_grupo_cercano": 0.0,
                },
            )
            if grupos_celda:
                tamanos = pd.Series(etiquetas_dbscan).value_counts()
                puntuacion_dbscan = float(
                    max(int(tamanos.loc[grupo]) for grupo in set(grupos_celda))
                )
            else:
                puntuacion_dbscan = 0.0
            puntuacion_dbscan_nearest = (
                float(dbscan_base["dbscan_tamano_grupo_cercano"])
                if float(dbscan_base["dbscan_distancia_m"])
                <= configuracion.dbscan_eps_m
                else 0.0
            )

            fila_features: dict[str, float | int | str] = {
                "celda_id": celda_id,
                "celda_x": int(fila.celda_x),
                "celda_y": int(fila.celda_y),
                "origen_ventana": origen,
                "ventana_objetivo": origen + 1,
                "conteo_t": float(valores_historia[-1]),
                "conteo_t_1": float(valores_historia[-2]),
                "conteo_t_2": float(valores_historia[-3]),
                "media_movil_3": float(np.mean(valores_historia)),
                "acumulado_historico": float(acumulado),
                "vecinos_suma_t": float(suma_vecinos[celda_id]),
                "vecinos_media_movil_3": float(np.mean(vecindad)),
                "total_distrito_t": float(total_distrito),
                "proporcion_origen_ciudadano_t": proporcion_ciudadana,
                "proporcion_turno_noche_t": turno_noche,
                "proporcion_patrimonio_t": patrimonio,
                "dbscan_pertenece_t": float(dbscan_base["dbscan_pertenece"]),
                "dbscan_distancia_m_t": float(dbscan_base["dbscan_distancia_m"]),
                "dbscan_tamano_grupo_cercano_t": float(
                    dbscan_base["dbscan_tamano_grupo_cercano"]
                ),
                "persistencia": float(valores_historia[-1]),
                "promedio_historico": float(acumulado / origen),
                "kde_historica": float(puntuacion_kde[indice]),
                "dbscan_historico": puntuacion_dbscan_nearest or puntuacion_dbscan,
            }
            for categoria_indice, categoria in enumerate(origenes):
                fila_features[f"proporcion_origen_{categoria_indice:02d}_t"] = (
                    proporciones_origen[categoria]
                )
            if origen + 1 <= ultima_ventana:
                fila_features["objetivo"] = respuesta[(origen + 1, celda_id)]
            else:
                fila_features["objetivo"] = np.nan
            caracteristicas.append(fila_features)
        resultados.append(pd.DataFrame(caracteristicas))

    if not resultados:
        raise ValueError("No se pudieron generar filas para los orígenes temporales.")
    return pd.concat(resultados, ignore_index=True)
