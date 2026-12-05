"""Lectura validada de la configuración de la experimentación."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import re

import yaml


@dataclass(frozen=True, slots=True)
class Configuracion:
    """Parámetros tipados que gobiernan todas las etapas del experimento."""

    raiz: Path
    ruta_csv: str
    id_drive: str
    sha256_esperado: str
    distrito_id: str
    poligono_distrital: Path | None
    fecha_inicio: date
    fecha_fin_panel: date
    fecha_fin_fuente: date
    dias_por_ventana: int
    cantidad_ventanas: int
    ventanas_huella: int
    primera_ventana_objetivo: int
    tamano_celda_m: int
    origen_cuadricula_m: int
    minimo_registros_etiqueta: int
    cuantil_etiqueta: float
    cuantil_sensibilidad: float
    dbscan_eps_m: int
    dbscan_min_pts: int
    hdbscan_tamanos_minimos: tuple[int, ...]
    dbscan_eps_sensibilidad: tuple[int, ...]
    dbscan_min_pts_sensibilidad: tuple[int, ...]
    monte_carlo_simulaciones: int
    monte_carlo_alfa: float
    regla_ancho_banda: str
    permutaciones_temporales: int
    semilla: int
    pliegues: tuple[tuple[int, int], ...]
    ventanas_ajuste_interno: int
    logistica_c: tuple[float, ...]
    bosque_arboles: tuple[int, ...]
    bosque_profundidades: tuple[int | None, ...]
    bosque_minimo_hoja: tuple[int, ...]
    lightgbm_arboles: tuple[int, ...]
    lightgbm_tasas: tuple[float, ...]
    lightgbm_hojas: tuple[int, ...]
    bootstrap_replicas: int
    bootstrap_lado_celdas: int
    bootstrap_lados_sensibilidad: tuple[int, ...]
    tamanos_celda_sensibilidad: tuple[int, ...]
    ventanas_dias_sensibilidad: tuple[int, ...]
    jitter_maximo_m: int
    origenes_ciudadanos: tuple[str, ...]

    @property
    def ruta_archivo_csv(self) -> Path:
        """Devuelve la ruta absoluta del CSV dentro del proyecto."""
        return self.raiz / self.ruta_csv

    @property
    def ruta_resultados(self) -> Path:
        """Devuelve el directorio donde se guardan las ejecuciones."""
        return self.raiz / "results"


def _mapa(valor: object, nombre: str) -> Mapping[str, object]:
    if not isinstance(valor, Mapping):
        raise ValueError(f"La sección '{nombre}' debe ser un mapa YAML.")
    return valor


def _texto(mapa: Mapping[str, object], clave: str) -> str:
    valor = mapa.get(clave)
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"El parámetro '{clave}' debe ser un texto no vacío.")
    return valor.strip()


def _entero(mapa: Mapping[str, object], clave: str) -> int:
    valor = mapa.get(clave)
    if isinstance(valor, bool) or not isinstance(valor, int):
        raise ValueError(f"El parámetro '{clave}' debe ser un entero.")
    return valor


def _decimal(mapa: Mapping[str, object], clave: str) -> float:
    valor = mapa.get(clave)
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ValueError(f"El parámetro '{clave}' debe ser numérico.")
    return float(valor)


def _fecha(mapa: Mapping[str, object], clave: str) -> date:
    texto = _texto(mapa, clave)
    try:
        return date.fromisoformat(texto)
    except ValueError as exc:
        raise ValueError(
            f"El parámetro '{clave}' debe tener el formato AAAA-MM-DD."
        ) from exc


def _lista(mapa: Mapping[str, object], clave: str) -> Sequence[object]:
    valor = mapa.get(clave)
    if not isinstance(valor, Sequence) or isinstance(valor, (str, bytes)):
        raise ValueError(f"El parámetro '{clave}' debe ser una lista.")
    return valor


def _lista_enteros(
    mapa: Mapping[str, object], clave: str
) -> tuple[int, ...]:
    valores = _lista(mapa, clave)
    if any(isinstance(valor, bool) or not isinstance(valor, int) for valor in valores):
        raise ValueError(f"Todos los elementos de '{clave}' deben ser enteros.")
    return tuple(int(valor) for valor in valores)


def _lista_decimales(
    mapa: Mapping[str, object], clave: str
) -> tuple[float, ...]:
    valores = _lista(mapa, clave)
    if any(
        isinstance(valor, bool) or not isinstance(valor, (int, float))
        for valor in valores
    ):
        raise ValueError(f"Todos los elementos de '{clave}' deben ser numéricos.")
    return tuple(float(valor) for valor in valores)


def _lista_textos(
    mapa: Mapping[str, object], clave: str
) -> tuple[str, ...]:
    valores = _lista(mapa, clave)
    if any(not isinstance(valor, str) for valor in valores):
        raise ValueError(f"Todos los elementos de '{clave}' deben ser texto.")
    return tuple(valor.strip() for valor in valores if valor.strip())


def _profundidades(
    mapa: Mapping[str, object], clave: str
) -> tuple[int | None, ...]:
    valores = _lista(mapa, clave)
    resultado: list[int | None] = []
    for valor in valores:
        if valor is None:
            resultado.append(None)
        elif isinstance(valor, int) and not isinstance(valor, bool):
            resultado.append(valor)
        else:
            raise ValueError(
                f"Los elementos de '{clave}' deben ser enteros o nulos."
            )
    return tuple(resultado)


def _leer_pliegues(
    valores: Sequence[object],
) -> tuple[tuple[int, int], ...]:
    pliegues: list[tuple[int, int]] = []
    for numero, valor in enumerate(valores, start=1):
        fila = _mapa(valor, f"validacion.pliegues[{numero}]")
        fin_entrenamiento = _entero(fila, "entrenamiento_hasta")
        ventana_prueba = _entero(fila, "prueba")
        if ventana_prueba != fin_entrenamiento + 1:
            raise ValueError(
                f"El pliegue {numero} debe probar la ventana siguiente "
                "a la última ventana de entrenamiento."
            )
        pliegues.append((fin_entrenamiento, ventana_prueba))
    return tuple(pliegues)


def cargar_configuracion(ruta: Path) -> Configuracion:
    """Lee el YAML y falla explícitamente si falta o es inválido un parámetro."""
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró la configuración: {ruta}")

    documento = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    raiz_datos = _mapa(documento, "raíz")
    drive = _mapa(raiz_datos.get("drive"), "drive")
    periodo = _mapa(raiz_datos.get("periodo"), "periodo")
    panel = _mapa(raiz_datos.get("panel"), "panel")
    agrupamiento = _mapa(raiz_datos.get("agrupamiento"), "agrupamiento")
    monte_carlo = _mapa(raiz_datos.get("monte_carlo"), "monte_carlo")
    validacion = _mapa(raiz_datos.get("validacion"), "validacion")
    modelos = _mapa(raiz_datos.get("modelos"), "modelos")
    logistica = _mapa(modelos.get("logistica"), "modelos.logistica")
    bosque = _mapa(modelos.get("bosque_aleatorio"), "modelos.bosque_aleatorio")
    lightgbm = _mapa(modelos.get("lightgbm"), "modelos.lightgbm")
    bootstrap = _mapa(raiz_datos.get("bootstrap"), "bootstrap")
    robustez = _mapa(raiz_datos.get("robustez"), "robustez")

    poligono_valor = raiz_datos.get("poligono_distrital")
    if poligono_valor is None:
        poligono = None
    elif isinstance(poligono_valor, str) and poligono_valor.strip():
        poligono = ruta.parent / poligono_valor
    else:
        raise ValueError(
            "'poligono_distrital' debe ser una ruta o null."
        )

    hash_csv = _texto(drive, "expected_sha256")
    if re.fullmatch(r"[0-9a-fA-F]{64}", hash_csv) is None:
        raise ValueError("'expected_sha256' debe contener 64 caracteres hexadecimales.")

    configuracion = Configuracion(
        raiz=ruta.resolve().parent,
        ruta_csv=_texto(raiz_datos, "raw_csv"),
        id_drive=_texto(drive, "file_id"),
        sha256_esperado=hash_csv.lower(),
        distrito_id=_texto(raiz_datos, "distrito_id"),
        poligono_distrital=poligono,
        fecha_inicio=_fecha(periodo, "inicio"),
        fecha_fin_panel=_fecha(periodo, "fin_panel"),
        fecha_fin_fuente=_fecha(periodo, "fin_fuente"),
        dias_por_ventana=_entero(periodo, "dias_por_ventana"),
        cantidad_ventanas=_entero(periodo, "cantidad_ventanas"),
        ventanas_huella=_entero(periodo, "ventanas_iniciales_huella"),
        primera_ventana_objetivo=_entero(
            periodo, "primera_ventana_objetivo"
        ),
        tamano_celda_m=_entero(panel, "tamano_celda_m"),
        origen_cuadricula_m=_entero(panel, "origen_cuadricula_m"),
        minimo_registros_etiqueta=_entero(
            panel, "min_registros_concentracion"
        ),
        cuantil_etiqueta=_decimal(panel, "cuantil_concentracion"),
        cuantil_sensibilidad=_decimal(panel, "cuantil_sensibilidad"),
        dbscan_eps_m=_entero(agrupamiento, "dbscan_eps_m"),
        dbscan_min_pts=_entero(agrupamiento, "dbscan_min_pts"),
        hdbscan_tamanos_minimos=_lista_enteros(
            agrupamiento, "hdbscan_tamanos_minimos"
        ),
        dbscan_eps_sensibilidad=_lista_enteros(
            agrupamiento, "eps_sensibilidad_m"
        ),
        dbscan_min_pts_sensibilidad=_lista_enteros(
            agrupamiento, "min_pts_sensibilidad"
        ),
        monte_carlo_simulaciones=_entero(monte_carlo, "simulaciones"),
        monte_carlo_alfa=_decimal(monte_carlo, "alfa"),
        regla_ancho_banda=_texto(monte_carlo, "regla_ancho_banda"),
        permutaciones_temporales=_entero(
            monte_carlo, "permutaciones_temporales"
        ),
        semilla=_entero(validacion, "semilla"),
        pliegues=_leer_pliegues(_lista(validacion, "pliegues")),
        ventanas_ajuste_interno=_entero(
            validacion, "ventanas_iniciales_ajuste_interno"
        ),
        logistica_c=_lista_decimales(logistica, "C"),
        bosque_arboles=_lista_enteros(bosque, "arboles"),
        bosque_profundidades=_profundidades(
            bosque, "profundidad_maxima"
        ),
        bosque_minimo_hoja=_lista_enteros(
            bosque, "minimo_muestras_hoja"
        ),
        lightgbm_arboles=_lista_enteros(lightgbm, "arboles"),
        lightgbm_tasas=_lista_decimales(lightgbm, "tasa_aprendizaje"),
        lightgbm_hojas=_lista_enteros(lightgbm, "hojas"),
        bootstrap_replicas=_entero(bootstrap, "replicas"),
        bootstrap_lado_celdas=_entero(
            bootstrap, "lado_bloque_celdas"
        ),
        bootstrap_lados_sensibilidad=_lista_enteros(
            bootstrap, "lados_sensibilidad"
        ),
        tamanos_celda_sensibilidad=_lista_enteros(
            robustez, "tamanos_celda_m"
        ),
        ventanas_dias_sensibilidad=_lista_enteros(
            robustez, "ventanas_dias"
        ),
        jitter_maximo_m=_entero(robustez, "jitter_maximo_m"),
        origenes_ciudadanos=_lista_textos(
            robustez, "origenes_ciudadanos"
        ),
    )

    if configuracion.dias_por_ventana < 1:
        raise ValueError("'dias_por_ventana' debe ser positivo.")
    if configuracion.cantidad_ventanas < 1:
        raise ValueError("'cantidad_ventanas' debe ser positivo.")
    if configuracion.ventanas_huella < 1 or (
        configuracion.ventanas_huella >= configuracion.cantidad_ventanas
    ):
        raise ValueError(
            "'ventanas_iniciales_huella' debe estar entre 1 y el total de ventanas."
        )
    fin_calculado = configuracion.fecha_inicio + timedelta(
        days=(
            configuracion.dias_por_ventana
            * configuracion.cantidad_ventanas
            - 1
        )
    )
    if fin_calculado != configuracion.fecha_fin_panel:
        raise ValueError(
            "El periodo final no coincide con la duración y cantidad "
            "de ventanas configuradas."
        )
    if configuracion.fecha_fin_fuente < configuracion.fecha_fin_panel:
        raise ValueError("La fecha final de la fuente no puede preceder al panel.")
    if configuracion.tamano_celda_m <= 0:
        raise ValueError("'tamano_celda_m' debe ser positivo.")
    if configuracion.minimo_registros_etiqueta <= 0:
        raise ValueError("'min_registros_concentracion' debe ser positivo.")
    if not 0 < configuracion.monte_carlo_alfa < 1:
        raise ValueError("'alfa' debe estar estrictamente entre 0 y 1.")
    if configuracion.monte_carlo_simulaciones < 1:
        raise ValueError("'simulaciones' debe ser positivo.")
    if configuracion.permutaciones_temporales < 1:
        raise ValueError("'permutaciones_temporales' debe ser positivo.")
    if configuracion.dbscan_eps_m <= 0 or configuracion.dbscan_min_pts <= 0:
        raise ValueError("Los parámetros principales de DBSCAN deben ser positivos.")
    if configuracion.bootstrap_replicas < 1:
        raise ValueError("'replicas' debe ser positivo.")
    if configuracion.bootstrap_lado_celdas < 1 or any(
        lado < 1 for lado in configuracion.bootstrap_lados_sensibilidad
    ):
        raise ValueError("Los lados de los bloques bootstrap deben ser positivos.")
    if any(fin >= prueba for fin, prueba in configuracion.pliegues):
        raise ValueError("Cada ventana de prueba debe ser posterior al entrenamiento.")
    if any(prueba > configuracion.cantidad_ventanas for _, prueba in configuracion.pliegues):
        raise ValueError("Un pliegue excede la última ventana configurada.")
    if configuracion.ventanas_ajuste_interno < 1:
        raise ValueError("'ventanas_iniciales_ajuste_interno' debe ser positivo.")
    if not 0 < configuracion.cuantil_etiqueta < 1:
        raise ValueError("'cuantil_concentracion' debe estar entre 0 y 1.")
    if not 0 < configuracion.cuantil_sensibilidad < 1:
        raise ValueError("'cuantil_sensibilidad' debe estar entre 0 y 1.")
    if not configuracion.pliegues:
        raise ValueError("Debe configurarse al menos un pliegue temporal.")
    if not configuracion.logistica_c:
        raise ValueError("La búsqueda de C de la regresión logística está vacía.")
    if not configuracion.bosque_arboles or not configuracion.bosque_minimo_hoja:
        raise ValueError("La rejilla de Random Forest debe tener valores.")
    if not configuracion.lightgbm_arboles or not configuracion.lightgbm_hojas:
        raise ValueError("La rejilla de LightGBM debe tener valores.")
    return configuracion
