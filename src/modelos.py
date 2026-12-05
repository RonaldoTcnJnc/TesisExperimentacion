"""Ajuste cronológico de clasificadores, líneas base y métricas de prioridad."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import product

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from src.configuracion import Configuracion


LINEAS_BASE: tuple[str, ...] = (
    "persistencia",
    "promedio_historico",
    "kde_historica",
    "dbscan_historico",
)
CARACTERISTICAS_EXCLUIDAS: tuple[str, ...] = (
    "celda_id",
    "celda_x",
    "celda_y",
    "origen_ventana",
    "ventana_objetivo",
    "objetivo",
    *LINEAS_BASE,
)


def _columnas_predictoras(datos: pd.DataFrame) -> list[str]:
    return [columna for columna in datos.columns if columna not in CARACTERISTICAS_EXCLUIDAS]


def _matriz_predictora(datos: pd.DataFrame) -> pd.DataFrame:
    return datos[_columnas_predictoras(datos)].astype(float)


def crear_modelo(
    nombre: str,
    parametros: Mapping[str, object],
    semilla: int,
) -> Pipeline:
    """Construye modelos con imputación entrenada en cada pliegue."""
    imputador = SimpleImputer(strategy="median", add_indicator=True)
    imputador.set_output(transform="pandas")
    pasos: list[tuple[str, object]] = [("imputacion", imputador)]
    if nombre == "logistica":
        clasificador = LogisticRegression(
            C=float(parametros["C"]),
            class_weight="balanced",
            max_iter=5000,
            random_state=semilla,
            solver="lbfgs",
        )
        pasos.append(("escalado", StandardScaler()))
    elif nombre == "bosque_aleatorio":
        clasificador = RandomForestClassifier(
            n_estimators=int(parametros["arboles"]),
            max_depth=parametros["profundidad_maxima"],
            min_samples_leaf=int(parametros["minimo_muestras_hoja"]),
            class_weight="balanced",
            random_state=semilla,
            n_jobs=1,
        )
    elif nombre == "lightgbm":
        from lightgbm import LGBMClassifier

        clasificador = LGBMClassifier(
            n_estimators=int(parametros["arboles"]),
            learning_rate=float(parametros["tasa_aprendizaje"]),
            num_leaves=int(parametros["hojas"]),
            class_weight="balanced",
            random_state=semilla,
            n_jobs=1,
            verbosity=-1,
        )
    else:
        raise ValueError(f"Modelo no reconocido: {nombre}")
    pasos.append(("clasificador", clasificador))
    return Pipeline(pasos)


def _candidatos(configuracion: Configuracion) -> dict[str, list[dict[str, object]]]:
    """Expande las rejillas explícitas del archivo YAML."""
    return {
        "logistica": [
            {"C": c} for c in configuracion.logistica_c
        ],
        "bosque_aleatorio": [
            {
                "arboles": arboles,
                "profundidad_maxima": profundidad,
                "minimo_muestras_hoja": hoja,
            }
            for arboles, profundidad, hoja in product(
                configuracion.bosque_arboles,
                configuracion.bosque_profundidades,
                configuracion.bosque_minimo_hoja,
            )
        ],
        "lightgbm": [
            {
                "arboles": arboles,
                "tasa_aprendizaje": tasa,
                "hojas": hojas,
            }
            for arboles, tasa, hojas in product(
                configuracion.lightgbm_arboles,
                configuracion.lightgbm_tasas,
                configuracion.lightgbm_hojas,
            )
        ],
    }


def _pliegues_internos(
    datos: pd.DataFrame,
    ventanas_iniciales: int,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    ventanas = sorted(datos["ventana_objetivo"].unique().tolist())
    if len(ventanas) <= ventanas_iniciales:
        return
    for ventana_validacion in ventanas[ventanas_iniciales:]:
        entrenamiento = datos.loc[datos["ventana_objetivo"].lt(ventana_validacion)]
        validacion = datos.loc[
            datos["ventana_objetivo"].eq(ventana_validacion)
        ]
        if not entrenamiento.empty and not validacion.empty:
            yield entrenamiento, validacion


def _promedio_precision(
    y_real: pd.Series | np.ndarray,
    puntuacion: np.ndarray,
) -> float:
    reales = np.asarray(y_real, dtype=int)
    if not np.any(reales == 1):
        return float("nan")
    return float(average_precision_score(reales, puntuacion))


def _ajustar_modelo(
    nombre: str,
    datos: pd.DataFrame,
    parametros: Mapping[str, object],
    semilla: int,
) -> Pipeline:
    y = datos["objetivo"].astype(int)
    if y.nunique() != 2:
        raise ValueError(
            f"No se puede ajustar {nombre}: el entrenamiento contiene "
            f"{y.nunique()} sola clase."
        )
    modelo = crear_modelo(nombre, parametros, semilla)
    modelo.fit(_matriz_predictora(datos), y)
    return modelo


def seleccionar_modelo(
    nombre: str,
    entrenamiento: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[dict[str, object], float]:
    """Elige hiperparámetros por promedio de precisión en origen móvil interno."""
    candidatos = _candidatos(configuracion)[nombre]
    resultados: list[tuple[float, dict[str, object]]] = []
    pliegues = list(
        _pliegues_internos(
            entrenamiento,
            configuracion.ventanas_ajuste_interno,
        )
    )
    if not pliegues:
        raise ValueError(
            f"No hay suficientes ventanas internas para ajustar {nombre}."
        )

    for parametros in candidatos:
        puntuaciones: list[float] = []
        for datos_entrenamiento, datos_validacion in pliegues:
            y_entrenamiento = datos_entrenamiento["objetivo"].astype(int)
            if y_entrenamiento.nunique() != 2:
                continue
            modelo = _ajustar_modelo(
                nombre,
                datos_entrenamiento,
                parametros,
                configuracion.semilla,
            )
            probabilidad = modelo.predict_proba(
                _matriz_predictora(datos_validacion)
            )[:, 1]
            puntuacion = _promedio_precision(
                datos_validacion["objetivo"], probabilidad
            )
            if np.isfinite(puntuacion):
                puntuaciones.append(puntuacion)
        if puntuaciones:
            resultados.append((float(np.mean(puntuaciones)), parametros))

    if not resultados:
        raise ValueError(
            f"Ninguna combinación de {nombre} pudo evaluarse con positivos "
            "en los pliegues internos."
        )
    # El orden original de la rejilla resuelve empates de forma determinista.
    mejor = max(resultados, key=lambda resultado: resultado[0])
    return mejor[1], mejor[0]


def seleccionar_linea_base(
    entrenamiento: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[str, float]:
    """Selecciona la línea base solo con puntuaciones de validación interna."""
    pliegues = list(
        _pliegues_internos(
            entrenamiento,
            configuracion.ventanas_ajuste_interno,
        )
    )
    resultados: list[tuple[float, str]] = []
    for nombre in LINEAS_BASE:
        puntuaciones: list[float] = []
        for _, validacion in pliegues:
            puntuacion = _promedio_precision(
                validacion["objetivo"],
                validacion[nombre].fillna(0).to_numpy(dtype=float),
            )
            if np.isfinite(puntuacion):
                puntuaciones.append(puntuacion)
        if puntuaciones:
            resultados.append((float(np.mean(puntuaciones)), nombre))
    if not resultados:
        raise ValueError(
            "No se pudo seleccionar una línea base en la validación interna."
        )
    mejor = max(resultados, key=lambda resultado: resultado[0])
    return mejor[1], mejor[0]


def calibrar_puntuacion(
    puntuaciones_entrenamiento: pd.Series,
    objetivos_entrenamiento: pd.Series,
    puntuaciones_prueba: pd.Series,
    semilla: int,
) -> np.ndarray:
    """Calibra cada puntuación base con datos de entrenamiento, nunca de prueba."""
    x_train = puntuaciones_entrenamiento.to_numpy(dtype=float)
    x_test = puntuaciones_prueba.to_numpy(dtype=float)
    mediana = float(np.nanmedian(x_train))
    x_train = np.where(np.isfinite(x_train), x_train, mediana)
    x_test = np.where(np.isfinite(x_test), x_test, mediana)
    desviacion = float(np.std(x_train))
    if desviacion == 0:
        desviacion = 1.0
    media = float(np.mean(x_train))
    x_train = ((x_train - media) / desviacion).reshape(-1, 1)
    x_test = ((x_test - media) / desviacion).reshape(-1, 1)
    y_train = objetivos_entrenamiento.astype(int)
    if y_train.nunique() != 2:
        raise ValueError("La calibración requiere ambas clases en entrenamiento.")
    calibrador = LogisticRegression(max_iter=1000, random_state=semilla)
    calibrador.fit(x_train, y_train)
    return calibrador.predict_proba(x_test)[:, 1]


def calcular_metricas(
    objetivos: pd.Series | np.ndarray,
    puntuacion: pd.Series | np.ndarray,
    probabilidad: pd.Series | np.ndarray,
    identificadores: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Calcula métricas de ordenamiento y probabilidad en una ventana."""
    reales = np.asarray(objetivos, dtype=int)
    puntajes = np.asarray(puntuacion, dtype=float)
    probabilidades = np.asarray(probabilidad, dtype=float)
    ids = np.asarray(identificadores, dtype=str)
    cantidad = len(reales)
    positivos = int(np.sum(reales == 1))

    if cantidad == 0:
        raise ValueError("No se pueden calcular métricas con una prueba vacía.")
    if len(puntajes) != cantidad or len(probabilidades) != cantidad:
        raise ValueError("Las predicciones y etiquetas tienen longitudes distintas.")

    orden = np.lexsort((ids, -puntajes))
    metricas: dict[str, float] = {
        "ap": _promedio_precision(reales, puntajes),
        "brier": float(brier_score_loss(reales, probabilidades)),
    }
    for porcentaje in (0.10, 0.20):
        seleccion = max(1, int(np.ceil(cantidad * porcentaje)))
        aciertos = int(reales[orden[:seleccion]].sum())
        nombre = int(porcentaje * 100)
        if positivos == 0:
            metricas[f"tasa_aciertos_{nombre}"] = float("nan")
            metricas[f"pai_{nombre}"] = float("nan")
        else:
            tasa = aciertos / positivos
            metricas[f"tasa_aciertos_{nombre}"] = float(tasa)
            metricas[f"pai_{nombre}"] = float(tasa / (seleccion / cantidad))
    return metricas


def ajustar_y_evaluar(
    predictores: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Evalúa los siete pliegues y genera una puntuación ilustrativa para ventana 17."""
    datos = predictores.loc[predictores["objetivo"].notna()].copy()
    resultados_metricas: list[dict[str, object]] = []
    predicciones: list[pd.DataFrame] = []
    selecciones: list[dict[str, object]] = []

    for numero_pliegue, (fin_entrenamiento, ventana_prueba) in enumerate(
        configuracion.pliegues,
        start=1,
    ):
        entrenamiento = datos.loc[
            datos["ventana_objetivo"].between(4, fin_entrenamiento)
        ].copy()
        prueba = datos.loc[
            datos["ventana_objetivo"].eq(ventana_prueba)
        ].copy()
        if entrenamiento.empty or prueba.empty:
            raise ValueError(
                f"El pliegue {numero_pliegue} no tiene filas de entrenamiento "
                "o prueba."
            )
        if entrenamiento["objetivo"].nunique() != 2:
            raise ValueError(
                f"El pliegue {numero_pliegue} no tiene ambas clases "
                "en entrenamiento."
            )

        nombres_modelo = ("logistica", "bosque_aleatorio", "lightgbm")
        modelos_entrenados: dict[str, tuple[Pipeline, float, dict[str, object]]] = {}
        for nombre in nombres_modelo:
            parametros, ap_interna = seleccionar_modelo(
                nombre, entrenamiento, configuracion
            )
            modelo = _ajustar_modelo(
                nombre,
                entrenamiento,
                parametros,
                configuracion.semilla,
            )
            modelos_entrenados[nombre] = (modelo, ap_interna, parametros)

        mejor_modelo = max(
            modelos_entrenados,
            key=lambda nombre: modelos_entrenados[nombre][1],
        )
        mejor_base, ap_base_interna = seleccionar_linea_base(
            entrenamiento, configuracion
        )
        selecciones.append(
            {
                "pliegue": numero_pliegue,
                "ventana_prueba": ventana_prueba,
                "modelo_seleccionado": mejor_modelo,
                "ap_interna_modelo": modelos_entrenados[mejor_modelo][1],
                "parametros_modelo": str(
                    modelos_entrenados[mejor_modelo][2]
                ),
                "linea_base_seleccionada": mejor_base,
                "ap_interna_linea_base": ap_base_interna,
            }
        )

        for nombre, (modelo, ap_interna, parametros) in modelos_entrenados.items():
            probabilidad = modelo.predict_proba(
                _matriz_predictora(prueba)
            )[:, 1]
            resultados_metricas.append(
                _fila_metricas(
                    numero_pliegue,
                    ventana_prueba,
                    nombre,
                    prueba,
                    probabilidad,
                    probabilidad,
                    nombre == mejor_modelo,
                    ap_interna,
                    str(parametros),
                )
            )
            predicciones.append(
                _tabla_predicciones(
                    numero_pliegue,
                    ventana_prueba,
                    nombre,
                    prueba,
                    probabilidad,
                    probabilidad,
                )
            )

        for nombre in LINEAS_BASE:
            probabilidad = calibrar_puntuacion(
                entrenamiento[nombre],
                entrenamiento["objetivo"],
                prueba[nombre],
                configuracion.semilla,
            )
            resultados_metricas.append(
                _fila_metricas(
                    numero_pliegue,
                    ventana_prueba,
                    nombre,
                    prueba,
                    prueba[nombre].fillna(0).to_numpy(dtype=float),
                    probabilidad,
                    nombre == mejor_base,
                    ap_base_interna if nombre == mejor_base else float("nan"),
                    "calibración logística entrenada dentro del pliegue",
                )
            )
            predicciones.append(
                _tabla_predicciones(
                    numero_pliegue,
                    ventana_prueba,
                    nombre,
                    prueba,
                    prueba[nombre].fillna(0).to_numpy(dtype=float),
                    probabilidad,
                )
            )

    proyeccion, seleccion_final = _pronosticar_ventana_17(
        predictores,
        configuracion,
    )
    return (
        pd.DataFrame(resultados_metricas),
        pd.concat(predicciones, ignore_index=True),
        pd.DataFrame(selecciones),
        {"predicciones_ventana_17": proyeccion, **seleccion_final},
    )


def _fila_metricas(
    pliegue: int,
    ventana: int,
    metodo: str,
    prueba: pd.DataFrame,
    puntuacion: np.ndarray,
    probabilidad: np.ndarray,
    seleccionado: bool,
    ap_interna: float,
    parametros: str,
) -> dict[str, object]:
    metricas = calcular_metricas(
        prueba["objetivo"],
        puntuacion,
        probabilidad,
        prueba["celda_id"],
    )
    return {
        "pliegue": pliegue,
        "ventana_prueba": ventana,
        "metodo": metodo,
        "seleccionado_en_entrenamiento": seleccionado,
        "ap_interna": ap_interna,
        "parametros": parametros,
        "n_celdas": len(prueba),
        "n_positivas": int(prueba["objetivo"].sum()),
        **metricas,
    }


def _tabla_predicciones(
    pliegue: int,
    ventana: int,
    metodo: str,
    prueba: pd.DataFrame,
    puntuacion: np.ndarray,
    probabilidad: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pliegue": pliegue,
            "ventana_objetivo": ventana,
            "metodo": metodo,
            "celda_id": prueba["celda_id"].to_numpy(),
            "celda_x": prueba["celda_x"].to_numpy(),
            "celda_y": prueba["celda_y"].to_numpy(),
            "objetivo": prueba["objetivo"].astype(int).to_numpy(),
            "puntuacion": puntuacion,
            "probabilidad": probabilidad,
        }
    )


def _pronosticar_ventana_17(
    predictores: pd.DataFrame,
    configuracion: Configuracion,
) -> tuple[pd.DataFrame, dict[str, object]]:
    entrenamiento = predictores.loc[
        predictores["objetivo"].notna()
        & predictores["ventana_objetivo"].between(4, 16)
    ].copy()
    prueba = predictores.loc[
        predictores["ventana_objetivo"].eq(17)
    ].copy()
    if entrenamiento.empty or prueba.empty:
        raise ValueError("Faltan datos para construir la puntuación de ventana 17.")

    nombres_modelo = ("logistica", "bosque_aleatorio", "lightgbm")
    seleccion_modelos = {
        nombre: seleccionar_modelo(nombre, entrenamiento, configuracion)
        for nombre in nombres_modelo
    }
    mejor_modelo = max(
        seleccion_modelos,
        key=lambda nombre: seleccion_modelos[nombre][1],
    )
    mejor_base, ap_base = seleccionar_linea_base(entrenamiento, configuracion)
    parametros, ap_interna = seleccion_modelos[mejor_modelo]
    modelo = _ajustar_modelo(
        mejor_modelo,
        entrenamiento,
        parametros,
        configuracion.semilla,
    )
    probabilidad_modelo = modelo.predict_proba(
        _matriz_predictora(prueba)
    )[:, 1]

    salida = prueba[["celda_id", "celda_x", "celda_y"]].copy()
    salida["metodo_seleccionado"] = mejor_modelo
    salida["probabilidad_modelo"] = probabilidad_modelo
    salida["puntuacion_modelo"] = probabilidad_modelo
    for nombre in LINEAS_BASE:
        salida[f"probabilidad_{nombre}"] = calibrar_puntuacion(
            entrenamiento[nombre],
            entrenamiento["objetivo"],
            prueba[nombre],
            configuracion.semilla,
        )
    return salida, {
        "modelo_final": mejor_modelo,
        "parametros_finales": str(parametros),
        "ap_interna_final": ap_interna,
        "linea_base_final": mejor_base,
        "ap_interna_linea_base_final": ap_base,
        "advertencia_pronostico": (
            "Ventana 17 ilustrativa; no existe observación posterior para validarla."
        ),
    }
