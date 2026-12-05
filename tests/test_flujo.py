from pathlib import Path

import numpy as np
import pandas as pd

from src.configuracion import cargar_configuracion
from src.espacial import analizar_temporal
from src.incertidumbre import _metricas_bootstrap_rapidas, bootstrap_bloques
from src.ingesta import limpiar_y_validar, parsear_fecha
from src.modelos import calcular_metricas
from src.panel import PanelEspaciotemporal, crear_etiquetas


ROOT = Path(__file__).resolve().parents[1]
CSV_EDA = ROOT.parent / "sipcop_san_sebastian_2025.csv"


def test_configuracion_fija_siete_pliegues_temporales() -> None:
    configuracion = cargar_configuracion(ROOT / "config.yaml")

    assert configuracion.dias_por_ventana == 15
    assert configuracion.cantidad_ventanas == 16
    assert configuracion.pliegues[0] == (9, 10)
    assert configuracion.pliegues[-1] == (15, 16)


def test_parsear_fecha_admite_mes_en_espanol_y_rechaza_fecha_invalida() -> None:
    assert parsear_fecha("agosto 23, 2025") == pd.Timestamp("2025-08-23")
    assert parsear_fecha("febrero 30, 2025") is None
    assert parsear_fecha("fecha desconocida") is None


def test_limpieza_preserva_bitacora_y_marca_casi_duplicados() -> None:
    configuracion = cargar_configuracion(ROOT / "config.yaml")

    resultado = limpiar_y_validar(CSV_EDA, configuracion)

    assert resultado.resumen["filas_originales"] == 996
    assert resultado.resumen["duplicados_exactos_excluidos"] == 10
    assert resultado.resumen["casi_duplicados_candidatos_csv_original"] == 70
    assert resultado.resumen["filas_finales"] == 981
    assert len(resultado.trazabilidad) == 996
    assert resultado.trazabilidad["estado"].eq("excluido").sum() == 15
    assert resultado.registros["casi_duplicado_candidato"].sum() > 0


def test_asociacion_temporal_usa_permutacion_si_falla_chi_cuadrado() -> None:
    configuracion = cargar_configuracion(ROOT / "config.yaml")
    fechas = pd.to_datetime(
        [
            "2025-01-03",
            "2025-02-03",
            "2025-03-03",
            "2025-04-03",
            "2025-01-04",
            "2025-01-05",
            "2025-02-04",
            "2025-02-05",
            "2025-03-04",
            "2025-03-05",
            "2025-04-04",
            "2025-04-05",
        ]
    )
    registros = pd.DataFrame(
        {
            "fila_fuente": range(len(fechas)),
            "fecha": fechas,
            "turno": ["mañana", "tarde", "noche"] * 4,
        }
    )
    agrupados = pd.DataFrame(
        {
            "fila_fuente": range(len(fechas)),
            "grupo_dbscan": [0] * 4 + [-1] * 8,
        }
    )

    resultado = analizar_temporal(registros, agrupados, configuracion)
    repetido = analizar_temporal(registros, agrupados, configuracion)
    temporal = resultado.loc[resultado["variable"].eq("mes")]

    assert temporal["metodo_contraste"].item() == "permutación condicional"
    assert (
        temporal["permutaciones"].item()
        == configuracion.permutaciones_temporales
    )
    assert temporal["frecuencias_esperadas_menores_5"].item() > 0
    assert temporal["p_sin_ajustar"].item() == repetido.loc[
        repetido["variable"].eq("mes"), "p_sin_ajustar"
    ].item()


def test_etiqueta_incluye_empates_y_exige_dos_registros() -> None:
    conteos = pd.DataFrame(
        {
            "celda_id": ["a", "b", "c", "d"],
            "celda_x": [0, 1, 2, 3],
            "celda_y": [0, 0, 0, 0],
            "centro_este_m": [200.0, 600.0, 1000.0, 1400.0],
            "centro_norte_m": [200.0] * 4,
            1: [1, 1, 1, 1],
            2: [0, 2, 4, 3],
        }
    )
    panel = PanelEspaciotemporal(
        conteos=conteos,
        celdas=conteos[
            [
                "celda_id",
                "celda_x",
                "celda_y",
                "centro_este_m",
                "centro_norte_m",
            ]
        ],
        ventanas=(1, 2),
    )

    etiquetas = crear_etiquetas(panel, cuantil=0.5, minimo_registros=2)
    objetivo = etiquetas.loc[etiquetas["ventana_objetivo"].eq(2)]

    assert objetivo.set_index("celda_id")["positiva"].to_dict() == {
        "a": False,
        "b": False,
        "c": True,
        "d": True,
    }


def test_metricas_resuelven_empates_por_id_de_celda() -> None:
    metricas = calcular_metricas(
        objetivos=np.array([1, 0, 1, 0]),
        puntuacion=np.array([0.5, 0.5, 0.5, 0.5]),
        probabilidad=np.array([0.5, 0.5, 0.5, 0.5]),
        identificadores=np.array(["b", "a", "d", "c"]),
    )

    assert metricas["pai_10"] == 0
    assert metricas["pai_20"] == 0
    assert metricas["ap"] == 0.5


def test_metricas_bootstrap_coinciden_con_calculo_principal() -> None:
    objetivos = np.array([1, 0, 1, 0, 0, 1])
    puntuaciones = np.array([0.8, 0.8, 0.7, 0.6, 0.2, 0.1])
    probabilidades = np.array([0.7, 0.6, 0.5, 0.4, 0.2, 0.1])
    identificadores = np.array(["c", "a", "b", "d", "e", "f"])

    principal = calcular_metricas(
        objetivos,
        puntuaciones,
        probabilidades,
        identificadores,
    )
    bootstrap = _metricas_bootstrap_rapidas(
        objetivos,
        puntuaciones,
        probabilidades,
        identificadores,
    )

    for metrica in ("pai_10", "pai_20", "tasa_aciertos_10", "ap", "brier"):
        assert np.isclose(principal[metrica], bootstrap[metrica])


def test_bootstrap_comparte_muestras_y_resume_intervalos() -> None:
    filas = []
    for pliegue in (1, 2):
        for metodo, desplazamiento in (("modelo", 0.0), ("base", 0.1)):
            for celda in range(8):
                filas.append(
                    {
                        "pliegue": pliegue,
                        "metodo": metodo,
                        "celda_id": str(celda),
                        "celda_x": celda,
                        "celda_y": 0,
                        "objetivo": int(celda % 2 == 0),
                        "puntuacion": 1.0 - celda / 10 - desplazamiento,
                        "probabilidad": 0.7 if celda % 2 == 0 else 0.2,
                    }
                )

    resultado = bootstrap_bloques(
        pd.DataFrame(filas),
        lados=(2,),
        replicas=5,
        semilla=42,
    )

    assert set(resultado["pliegue"]) == {"1", "2", "agregado"}
    assert set(resultado["metodo"]) == {"base", "modelo"}
    assert resultado["replicas_validas"].eq(5).all()
