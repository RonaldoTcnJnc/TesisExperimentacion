"""Variantes de resolución, umbral y composición de los registros."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import adjusted_rand_score

from src.configuracion import Configuracion
from src.panel import construir_panel, crear_etiquetas
from src.preparacion import preparar_registros


def _normalizar(serie: pd.Series) -> pd.Series:
    return serie.fillna("").astype("string").str.strip().str.upper()


def analizar_robustez(
    registros: pd.DataFrame,
    configuracion: Configuracion,
) -> dict[str, pd.DataFrame]:
    """Cuantifica el efecto de escalas y filtros sobre los datos y el panel."""
    filas_variantes: list[dict[str, int | float | str]] = []

    origenes = _normalizar(registros["origen"])
    ciudadanos = {valor.upper() for valor in configuracion.origenes_ciudadanos}
    origen_ciudadano = registros.loc[origenes.isin(ciudadanos)].copy()
    sin_exposicion = registros.loc[
        ~_normalizar(registros["modalidad"]).str.contains(
            "EXPOSICIÓN A PELIGRO",
            regex=False,
        )
    ].copy()
    sin_casi_duplicados = registros.drop_duplicates(
        subset=["fecha", "turno", "x", "y"],
        keep="first",
    ).copy()

    variantes = {
        "principal": registros,
        "solo_origen_ciudadano": origen_ciudadano,
        "sin_exposicion_a_peligro": sin_exposicion,
        "sin_casi_duplicados": sin_casi_duplicados,
    }
    for nombre, datos in variantes.items():
        filas_variantes.append(
            {
                "variante": nombre,
                "registros": len(datos),
                "celdas_400m": int(datos["celda_id"].nunique()),
                "casi_duplicados_marcados": int(
                    datos["casi_duplicado_candidato"].sum()
                ),
                "estado": (
                    "sin registros coincidentes con los orígenes configurados"
                    if nombre == "solo_origen_ciudadano" and datos.empty
                    else "revisión descriptiva de composición"
                ),
            }
        )

    transformador_inverso = Transformer.from_crs(
        "EPSG:32719", "EPSG:4326", always_xy=True
    )
    desplazamiento_este = np.random.default_rng(configuracion.semilla).uniform(
        -configuracion.jitter_maximo_m,
        configuracion.jitter_maximo_m,
        size=len(registros),
    )
    desplazamiento_norte = np.random.default_rng(
        configuracion.semilla + 1
    ).uniform(
        -configuracion.jitter_maximo_m,
        configuracion.jitter_maximo_m,
        size=len(registros),
    )
    este = registros["este_m"].to_numpy(dtype=float) + desplazamiento_este
    norte = registros["norte_m"].to_numpy(dtype=float) + desplazamiento_norte
    longitud, latitud = transformador_inverso.transform(este, norte)
    registros_desplazados = registros.copy()
    registros_desplazados["x"] = longitud
    registros_desplazados["y"] = latitud
    preparados_desplazados = preparar_registros(
        registros_desplazados,
        configuracion,
    )
    estabilidad_jitter = float(
        adjusted_rand_score(
            registros["celda_id"].astype(str),
            preparados_desplazados["celda_id"].astype(str),
        )
    )
    filas_variantes.append(
        {
            "variante": "desplazamiento_uniforme_hasta_55m",
            "registros": len(preparados_desplazados),
            "celdas_400m": int(preparados_desplazados["celda_id"].nunique()),
            "casi_duplicados_marcados": int(
                preparados_desplazados["casi_duplicado_candidato"].sum()
            ),
            "estado": f"ARI de asignación de celdas frente al caso base={estabilidad_jitter:.6f}",
        }
    )

    filas_resolucion: list[dict[str, int | float | str]] = []
    panel_principal = construir_panel(
        preparar_registros(registros, configuracion),
        configuracion,
    )
    for tamano in configuracion.tamanos_celda_sensibilidad:
        preparados = preparar_registros(
            registros,
            configuracion,
            tamano_celda_m=tamano,
        )
        panel = construir_panel(preparados, configuracion)
        etiquetas = crear_etiquetas(
            panel,
            configuracion.cuantil_etiqueta,
            configuracion.minimo_registros_etiqueta,
        )
        filas_resolucion.append(
            {
                "tamano_celda_m": tamano,
                "celdas_huella": len(panel.celdas),
                "celdas_activas_promedio": float(
                    etiquetas.groupby("ventana_objetivo")["conteo_objetivo"]
                    .apply(lambda serie: int(serie.gt(0).sum()))
                    .mean()
                ),
                "positivas_promedio": float(
                    etiquetas.groupby("ventana_objetivo")["positiva"].sum().mean()
                ),
                "prevalencia_promedio": float(etiquetas["positiva"].mean()),
            }
        )

    etiquetas_20 = crear_etiquetas(
        panel_principal,
        configuracion.cuantil_sensibilidad,
        configuracion.minimo_registros_etiqueta,
    )
    filas_resolucion.append(
        {
            "tamano_celda_m": configuracion.tamano_celda_m,
            "celdas_huella": len(panel_principal.celdas),
            "celdas_activas_promedio": float(
                etiquetas_20.groupby("ventana_objetivo")["conteo_objetivo"]
                .apply(lambda serie: int(serie.gt(0).sum()))
                .mean()
            ),
            "positivas_promedio": float(
                etiquetas_20.groupby("ventana_objetivo")["positiva"].sum().mean()
            ),
            "prevalencia_promedio": float(etiquetas_20["positiva"].mean()),
            "variante": "umbral_top_20_por_ciento",
        }
    )
    resoluciones = pd.DataFrame(filas_resolucion)
    if "variante" not in resoluciones:
        resoluciones["variante"] = "umbral_principal"
    else:
        resoluciones["variante"] = resoluciones["variante"].fillna(
            "umbral_principal"
        )

    dias_observados = (
        pd.Timestamp(configuracion.fecha_fin_panel)
        - pd.Timestamp(configuracion.fecha_inicio)
    ).days + 1
    filas_temporales: list[dict[str, int | str]] = []
    for dias in configuracion.ventanas_dias_sensibilidad:
        numero_ventanas = math.ceil(dias_observados / dias)
        pliegues_prueba = max(0, numero_ventanas - configuracion.ventanas_huella)
        filas_temporales.append(
            {
                "dias_por_ventana": dias,
                "ventanas_en_periodo": numero_ventanas,
                "ventanas_de_prueba_posibles_tras_huella": pliegues_prueba,
                "estado": (
                    "no permite prueba temporal posterior a la huella"
                    if pliegues_prueba == 0
                    else "diagnóstico de resolución; requiere regenerar pliegues"
                ),
            }
        )

    return {
        "variantes_datos": pd.DataFrame(filas_variantes),
        "resolucion_y_umbral": resoluciones,
        "ventanas_temporales": pd.DataFrame(filas_temporales),
    }
