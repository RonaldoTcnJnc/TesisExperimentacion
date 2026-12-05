"""Caracterización espacial, comparación de agrupamientos y prueba Monte Carlo."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import chi2_contingency, gaussian_kde, random_table
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score

from src.configuracion import Configuracion


RADIO_TIERRA_M = 6_371_000.0


def _ajustar_dbscan(
    longitud_latitud: np.ndarray,
    eps_m: int,
    min_pts: int,
) -> np.ndarray:
    """Aplica DBSCAN con haversine y convierte el radio de metros a radianes."""
    coordenadas = np.radians(longitud_latitud[:, [1, 0]])
    return DBSCAN(
        eps=eps_m / RADIO_TIERRA_M,
        min_samples=min_pts,
        metric="haversine",
        n_jobs=1,
    ).fit_predict(coordenadas)


def caracterizar_dbscan(
    registros: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resume grupos, ruido y comparación HDBSCAN sobre el periodo completo."""
    coordenadas = registros[["x", "y"]].to_numpy(dtype=float)
    etiquetas_dbscan = _ajustar_dbscan(
        coordenadas,
        configuracion.dbscan_eps_m,
        configuracion.dbscan_min_pts,
    )
    agrupados = registros[["fila_fuente", "celda_id", "ventana"]].copy()
    agrupados["grupo_dbscan"] = etiquetas_dbscan
    etiquetas_presentes = sorted(set(etiquetas_dbscan) - {-1})
    tamanos = pd.Series(etiquetas_dbscan).value_counts()
    tabla_grupos = pd.DataFrame(
        [
            {
                "grupo": grupo,
                "registros": int(tamanos.loc[grupo]),
                "celdas": int(
                    agrupados.loc[
                        agrupados["grupo_dbscan"].eq(grupo), "celda_id"
                    ].nunique()
                ),
                "ventanas_activas": int(
                    agrupados.loc[
                        agrupados["grupo_dbscan"].eq(grupo), "ventana"
                    ].nunique()
                ),
            }
            for grupo in etiquetas_presentes
        ]
    )
    if tabla_grupos.empty:
        tabla_grupos = pd.DataFrame(
            columns=["grupo", "registros", "celdas", "ventanas_activas"]
        )

    coordenadas_radianes = np.radians(coordenadas[:, [1, 0]])
    comparaciones: list[dict[str, float | int]] = []
    for tamano_minimo in configuracion.hdbscan_tamanos_minimos:
        etiquetas_hdbscan = HDBSCAN(
            min_cluster_size=tamano_minimo,
            min_samples=tamano_minimo,
            metric="haversine",
            n_jobs=1,
            copy=True,
        ).fit_predict(coordenadas_radianes)
        grupos_hdbscan = set(etiquetas_hdbscan) - {-1}
        comparaciones.append(
            {
                "min_cluster_size": tamano_minimo,
                "grupos": len(grupos_hdbscan),
                "porcentaje_ruido": float(np.mean(etiquetas_hdbscan == -1)),
                "ari_vs_dbscan": float(
                    adjusted_rand_score(etiquetas_dbscan, etiquetas_hdbscan)
                ),
            }
        )
    return agrupados, pd.DataFrame(comparaciones)


def _leer_area(
    registros: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[BaseGeometry, str]:
    """Usa el límite oficial o el rectángulo de las coordenadas válidas."""
    if configuracion.poligono_distrital is not None:
        ruta = configuracion.poligono_distrital
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el polígono distrital: {ruta}")
        poligonos = gpd.read_file(ruta)
        if poligonos.crs is None:
            raise ValueError("El polígono distrital no declara su sistema de referencia.")
        geometria = poligonos.to_crs("EPSG:4326").geometry.union_all()
        return geometria, "polígono distrital oficial"
    x_min, y_min = registros[["x", "y"]].min().to_numpy(dtype=float)
    x_max, y_max = registros[["x", "y"]].max().to_numpy(dtype=float)
    return box(x_min, y_min, x_max, y_max), "rectángulo envolvente observado"


def _muestrear_csr(
    cantidad: int,
    geometria: BaseGeometry,
    rng: np.random.Generator,
) -> np.ndarray:
    """Muestrea puntos uniformes dentro de la ventana espacial definida."""
    min_x, min_y, max_x, max_y = geometria.bounds
    seleccionados: list[tuple[float, float]] = []
    intentos = 0
    while len(seleccionados) < cantidad:
        intentos += 1
        if intentos > 10_000:
            raise RuntimeError("No se pudo completar una simulación CSR en el área.")
        faltan = cantidad - len(seleccionados)
        candidatos_x = rng.uniform(min_x, max_x, size=max(100, faltan * 2))
        candidatos_y = rng.uniform(min_y, max_y, size=max(100, faltan * 2))
        aceptados = [
            (float(x), float(y))
            for x, y in zip(candidatos_x, candidatos_y, strict=True)
            if geometria.covers(Point(float(x), float(y)))
        ]
        seleccionados.extend(aceptados[:faltan])
    return np.asarray(seleccionados[:cantidad], dtype=float)


def _muestrear_kde(
    kde: gaussian_kde,
    cantidad: int,
    geometria: BaseGeometry,
    rng: np.random.Generator,
    transformador_inverso: Transformer,
) -> np.ndarray:
    """Genera puntos KDE y rechaza los que quedan fuera de la misma ventana."""
    seleccionados: list[tuple[float, float]] = []
    intentos = 0
    while len(seleccionados) < cantidad:
        intentos += 1
        if intentos > 10_000:
            raise RuntimeError("No se pudo completar una simulación KDE en el área.")
        faltan = cantidad - len(seleccionados)
        candidatos = kde.resample(max(100, faltan * 2), seed=rng).T
        longitud, latitud = transformador_inverso.transform(
            candidatos[:, 0], candidatos[:, 1]
        )
        # La fuente redondea las ubicaciones a tres decimales; se replica esa
        # resolución para que la comparación no presuponga precisión inexistente.
        longitud = np.round(longitud, 3)
        latitud = np.round(latitud, 3)
        aceptados = [
            (float(x), float(y))
            for x, y in zip(longitud, latitud, strict=True)
            if geometria.covers(Point(float(x), float(y)))
        ]
        seleccionados.extend(aceptados[:faltan])
    return np.asarray(seleccionados[:cantidad], dtype=float)


def _holm(valores_p: list[float]) -> list[float]:
    if not valores_p:
        return []
    orden = np.argsort(valores_p)
    ajustados = np.empty(len(valores_p), dtype=float)
    acumulado = 0.0
    for posicion, indice in enumerate(orden):
        acumulado = max(
            acumulado,
            min(1.0, (len(valores_p) - posicion) * valores_p[indice]),
        )
        ajustados[indice] = acumulado
    return ajustados.tolist()


def contraste_monte_carlo(
    registros: pd.DataFrame,
    agrupados: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Contrasta tamaños observados frente a CSR y KDE con corrección de Holm."""
    puntos_utm = registros[["este_m", "norte_m"]].to_numpy(dtype=float).T
    try:
        kde = gaussian_kde(puntos_utm, bw_method=configuracion.regla_ancho_banda)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "La KDE Monte Carlo no pudo estimarse con la covarianza observada."
        ) from exc

    geometria, descripcion_area = _leer_area(registros, configuracion)
    transformador_inverso = Transformer.from_crs(
        "EPSG:32719", "EPSG:4326", always_xy=True
    )
    rng = np.random.default_rng(configuracion.semilla)
    maximos_csr = np.empty(configuracion.monte_carlo_simulaciones, dtype=int)
    maximos_kde = np.empty(configuracion.monte_carlo_simulaciones, dtype=int)

    def mayor_grupo(puntos: np.ndarray) -> int:
        etiquetas = _ajustar_dbscan(
            puntos,
            configuracion.dbscan_eps_m,
            configuracion.dbscan_min_pts,
        )
        tamanos = pd.Series(etiquetas).loc[lambda serie: serie.ge(0)].value_counts()
        return int(tamanos.max()) if not tamanos.empty else 0

    for indice in range(configuracion.monte_carlo_simulaciones):
        puntos_csr = _muestrear_csr(len(registros), geometria, rng)
        puntos_kde = _muestrear_kde(
            kde,
            len(registros),
            geometria,
            rng,
            transformador_inverso,
        )
        maximos_csr[indice] = mayor_grupo(puntos_csr)
        maximos_kde[indice] = mayor_grupo(puntos_kde)

    grupos_observados = (
        agrupados.loc[agrupados["grupo_dbscan"].ge(0)]
        .groupby("grupo_dbscan")
        .size()
        .rename("tamano_observado")
        .rename_axis("grupo")
        .reset_index()
    )
    filas: list[dict[str, int | float]] = []
    for fila in grupos_observados.itertuples(index=False):
        p_csr = float(
            (1 + np.sum(maximos_csr >= fila.tamano_observado))
            / (configuracion.monte_carlo_simulaciones + 1)
        )
        p_kde = float(
            (1 + np.sum(maximos_kde >= fila.tamano_observado))
            / (configuracion.monte_carlo_simulaciones + 1)
        )
        filas.append(
            {
                "grupo": int(fila.grupo),
                "tamano_observado": int(fila.tamano_observado),
                "p_csr": p_csr,
                "p_kde": p_kde,
            }
        )
    tabla = pd.DataFrame(filas)
    if not tabla.empty:
        tabla["p_csr_holm"] = _holm(tabla["p_csr"].tolist())
        tabla["p_kde_holm"] = _holm(tabla["p_kde"].tolist())
        tabla["hotspot_csr"] = tabla["p_csr_holm"].le(
            configuracion.monte_carlo_alfa
        )
        tabla["hotspot_kde"] = tabla["p_kde_holm"].le(
            configuracion.monte_carlo_alfa
        )
    maxima = pd.DataFrame(
        {
            "simulacion": np.arange(1, configuracion.monte_carlo_simulaciones + 1),
            "maximo_csr": maximos_csr,
            "maximo_kde": maximos_kde,
        }
    )
    metadatos: dict[str, object] = {
        "simulaciones": configuracion.monte_carlo_simulaciones,
        "semilla": configuracion.semilla,
        "n_puntos_por_simulacion": len(registros),
        "area_espacial": descripcion_area,
        "alfa": configuracion.monte_carlo_alfa,
        "ancho_banda_kde_factor": float(kde.factor),
        "cuantizacion_replicada_grados": 0.001,
        "metodo_ajuste_multiples": "Holm sobre tamaños máximos simulados",
    }
    return tabla, maxima, metadatos


def analizar_temporal(
    registros: pd.DataFrame,
    agrupados: pd.DataFrame,
    configuracion: Configuracion,
) -> pd.DataFrame:
    """Contrasta categorías temporales con chi-cuadrado o permutación condicional."""
    datos = registros[["fila_fuente", "fecha", "turno"]].copy()
    datos["dia_semana"] = datos["fecha"].dt.day_of_week
    datos["mes"] = datos["fecha"].dt.month
    datos = datos.merge(
        agrupados[["fila_fuente", "grupo_dbscan"]],
        on="fila_fuente",
        how="left",
        validate="one_to_one",
    )
    filas: list[dict[str, int | float | str]] = []
    grupos = sorted(set(datos["grupo_dbscan"].astype(int)) - {-1})
    variables = ("turno", "dia_semana", "mes")
    for grupo in grupos:
        dentro = datos["grupo_dbscan"].eq(grupo)
        for indice_variable, variable in enumerate(variables):
            tabla = pd.crosstab(dentro, datos[variable].fillna("SIN DATO"))
            chi2, p_valor, _, esperadas = chi2_contingency(
                tabla,
                correction=False,
            )
            metodo = "chi-cuadrado de Pearson"
            permutaciones = 0
            necesita_permutacion = (esperadas < 1).any() or (
                (esperadas < 5).sum() / esperadas.size > 0.20
            )
            if necesita_permutacion:
                simuladas = random_table.rvs(
                    tabla.sum(axis=1).to_numpy(),
                    tabla.sum(axis=0).to_numpy(),
                    size=configuracion.permutaciones_temporales,
                    method="patefield",
                    random_state=np.random.default_rng(
                        configuracion.semilla
                        + grupo * len(variables)
                        + indice_variable
                    ),
                )
                chi2_simulado = np.sum(
                    (simuladas - esperadas) ** 2 / esperadas,
                    axis=(1, 2),
                )
                p_valor = float(
                    (
                        1
                        + np.count_nonzero(chi2_simulado >= chi2 - 1e-12)
                    )
                    / (configuracion.permutaciones_temporales + 1)
                )
                metodo = "permutación condicional"
                permutaciones = configuracion.permutaciones_temporales
            n = int(tabla.to_numpy().sum())
            minimo_dimension = min(tabla.shape)
            v_cramer = (
                float(np.sqrt(chi2 / (n * (minimo_dimension - 1))))
                if n > 0 and minimo_dimension > 1
                else 0.0
            )
            filas.append(
                {
                    "grupo": int(grupo),
                    "variable": variable,
                    "chi2": float(chi2),
                    "p_sin_ajustar": float(p_valor),
                    "v_cramer": v_cramer,
                    "n": n,
                    "metodo_contraste": metodo,
                    "frecuencia_esperada_minima": float(esperadas.min()),
                    "frecuencias_esperadas_menores_5": int(
                        (esperadas < 5).sum()
                    ),
                    "permutaciones": permutaciones,
                }
            )
    resultado = pd.DataFrame(filas)
    if not resultado.empty:
        resultado["p_holm_por_variable"] = np.nan
        for _, indices in resultado.groupby("variable").groups.items():
            resultado.loc[indices, "p_holm_por_variable"] = _holm(
                resultado.loc[indices, "p_sin_ajustar"].tolist()
            )
    return resultado


def sensibilidad_dbscan(
    registros: pd.DataFrame,
    etiquetas_base: pd.Series,
    configuracion: Configuracion,
) -> pd.DataFrame:
    """Compara la partición DBSCAN frente a la rejilla de radio y MinPts."""
    coordenadas = registros[["x", "y"]].to_numpy(dtype=float)
    filas: list[dict[str, int | float]] = []
    for eps_m in configuracion.dbscan_eps_sensibilidad:
        for min_pts in configuracion.dbscan_min_pts_sensibilidad:
            etiquetas = _ajustar_dbscan(coordenadas, eps_m, min_pts)
            filas.append(
                {
                    "eps_m": eps_m,
                    "min_pts": min_pts,
                    "grupos": len(set(etiquetas) - {-1}),
                    "porcentaje_ruido": float(np.mean(etiquetas == -1)),
                    "ari_vs_configuracion_principal": float(
                        adjusted_rand_score(etiquetas_base, etiquetas)
                    ),
                }
            )
    return pd.DataFrame(filas)
