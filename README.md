# Experimentación SIPCOP-M

Este directorio contiene el flujo reproducible computacionalmente para describir
los registros SIPCOP-M y evaluar la predicción de celdas con concentración alta
en la ventana quincenal siguiente. Los comentarios, nombres de salidas y mensajes
del proceso están en español.

## Requisitos previos

Antes de ejecutar el análisis, prepare una máquina con:

- Linux, macOS o Windows.
- Python 3.15.2, que es la versión de referencia usada para generar los
  resultados documentados.
- `pip` y el módulo `venv` de Python.
- Acceso a Internet para instalar las dependencias y, si no se proporciona el
  CSV localmente, descargarlo desde Google Drive.
- Aproximadamente 1 GB de espacio libre.

Los archivos fuente y carpetas `src/`, `tests/`, `config.yaml`,
`requirements.txt` y `run_all.py` están en la raíz de este repositorio
independiente. Para obtener el código:

```sh
git clone https://github.com/RonaldoTcnJnc/TesisExperimentacion.git
cd TesisExperimentacion
```

También puede descargar el repositorio como ZIP y extraerlo; en ese caso, abra
una terminal dentro de la carpeta extraída. No basta con copiar solo este
README: debe conservar también `src/`, `tests/`, `config.yaml` y
`requirements.txt`.

La ejecución puede hacerse en otra máquina con este entorno instalado. Para
comparar resultados con la corrida documentada, conserve la misma versión de
Python, dependencias, configuración, código y CSV. Otras versiones de Python o
plataformas pueden ejecutar el flujo si las dependencias se instalan, pero no
son el entorno de referencia y podrían producir diferencias numéricas.

## Linux y macOS: instalación independiente de la distribución

Estos comandos usan `uv` para instalar Python 3.15.2 y crear el entorno, por lo
que no dependen de que la distribución incluya esa versión en su gestor de
paquetes. Se requiere `curl`, `sh` y conexión a Internet. Desde la raíz clonada
del repositorio, copie y ejecute este bloque completo:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.15.2
uv venv --python 3.15.2 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip check --python .venv/bin/python
.venv/bin/python --version
.venv/bin/python -m pytest
```

La versión mostrada debe ser `Python 3.15.2` y las pruebas deben finalizar sin
fallos. `requirements.txt` instala las dependencias del análisis, gráficos,
proyección espacial, descarga y pruebas. Si ya tiene `uv` instalado, puede
omitir las dos primeras líneas. Estos comandos sirven para distribuciones Linux
habituales con glibc; para Alpine Linux u otra distribución donde Python no
pueda ejecutarse de forma nativa, utilice la alternativa con Docker de abajo.

### Alternativa para distribuciones sin Python nativo compatible

Si Docker está instalado y funcionando, desde la raíz del proyecto ejecute:

```sh
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/app" \
  -w /app \
  python:3.15.2-slim \
  sh -lc 'python -m venv /tmp/experiment-venv && /tmp/experiment-venv/bin/python -m pip install --upgrade pip && /tmp/experiment-venv/bin/python -m pip install -r requirements.txt && /tmp/experiment-venv/bin/python -m pytest && /tmp/experiment-venv/bin/python run_all.py --run-id reproducibilidad_docker'
```

El comando instala las dependencias, ejecuta las pruebas y, si estas pasan,
realiza la experimentación. Los resultados se guardan en
`results/reproducibilidad_docker/` dentro del repositorio.
El entorno temporal queda dentro del contenedor y los resultados pertenecen al
usuario actual. No se necesita instalar Python en el sistema anfitrión; sí se
necesita Docker con acceso a Internet.

## Preparación en Windows

Instale Python 3.15.2 y asegúrese de que el lanzador `py` esté disponible.
Desde la carpeta donde desea guardar el repositorio, clone el código y entre a
la carpeta:

```powershell
git clone https://github.com/RonaldoTcnJnc/TesisExperimentacion.git
cd TesisExperimentacion
```

Después cree el entorno e instale las dependencias:

```powershell
py -3.15 --version
py -3.15 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest
```

Compruebe que la primera orden indique `Python 3.15.2` y que las pruebas terminen
sin fallos. Si `py -3.15` no se reconoce, instale Python 3.15.2 y vuelva a
intentarlo.

## Obtención de los datos

La ejecución predeterminada busca este archivo dentro del repositorio:

```text
data/raw/sipcop_san_sebastian_2025.csv
```

Si el archivo no existe, `run_all.py` lo descarga automáticamente desde Google
Drive usando el identificador y el SHA-256 de `config.yaml`; `gdown` queda
instalado junto con las dependencias. Por tanto, con Internet disponible no se
requiere descargar el CSV manualmente. Si ya tiene el archivo, cópielo en esa
ruta antes de ejecutar el programa. Puede comprobar su integridad manualmente:

```bash
sha256sum data/raw/sipcop_san_sebastian_2025.csv
```

Linux/macOS deben mostrar:

```text
b04ceb90de3cc120f96aed2f95e2c9316b891063481d2d63bce5e9e6a190691a
```

En Windows PowerShell:

```powershell
Get-FileHash data\raw\sipcop_san_sebastian_2025.csv -Algorithm SHA256
```

El hash mostrado debe ser exactamente el mismo. Si el archivo local tiene otro
hash, no lo sobrescriba ni modifique: la ejecución se detendrá con un error
explícito. Si la descarga automática falla por falta de conexión o acceso a
Google Drive, obtenga una copia autorizada del CSV, colóquela en la ruta indicada
y verifique el hash antes de reintentar.

## Ejecutar la experimentación

```bash
.venv/bin/python run_all.py
```

Esto usa `config.yaml` y crea una ejecución con nombre basado en la fecha UTC.
En Windows PowerShell, use:

```powershell
.venv\Scripts\python.exe run_all.py
```

Para asignar un identificador fijo y facilitar la comparación entre corridas:

```bash
.venv/bin/python run_all.py --run-id prueba_01
```

En Windows:

```powershell
.venv\Scripts\python.exe run_all.py --run-id prueba_01
```

Para guardar fuera de `results/`:

```bash
.venv/bin/python run_all.py \
  --output /ruta/absoluta/de/resultados \
  --run-id prueba_02
```

En Windows PowerShell:

```powershell
.venv\Scripts\python.exe run_all.py `
  --output C:\ruta\absoluta\de\resultados `
  --run-id prueba_02
```

No se sobrescribe una ejecución existente. Si el mismo `run_id` ya existe,
el programa termina con `FileExistsError`.

Para usar otra configuración:

```bash
.venv/bin/python run_all.py \
  --config /ruta/absoluta/config.yaml \
  --output /ruta/absoluta/de/resultados \
  --run-id configuracion_alternativa
```

## Salidas y verificación

Cada ejecución genera:

```text
results/<run_id>/manifiesto.json
results/<run_id>/config.yaml
results/<run_id>/resumen_ingesta.json
results/<run_id>/tablas/*.csv
results/<run_id>/tablas/*.tex
results/<run_id>/figuras/*.pdf
results/<run_id>/figuras/*.png
```

Antes de comparar resultados, verifique en `manifiesto.json` que coincidan:

- `sha256_csv`.
- `semilla`, que debe ser `42`.
- `python`.
- `revision_git`.
- `versiones_paquetes`.
- El resumen de exclusiones y el conjunto final de 981 registros.

Para una repetición controlada, use el mismo identificador de corrida en cada
máquina (con un directorio de salida distinto o después de guardar la corrida
anterior), compare el hash del CSV, `config.yaml`, revisión de Git y versiones de
paquetes del manifiesto, y compare las tablas CSV. La fecha, duración, plataforma
y rutas pueden diferir. Las versiones de sistema operativo, Python o bibliotecas
numéricas también pueden ocasionar pequeñas diferencias; por eso la referencia
de comparación es el entorno fijado, no una garantía de igualdad binaria entre
cualquier plataforma.

## Etapas

1. **Ingesta y validación:** comprueba columnas, fechas, coordenadas y código
   distrital; excluye duplicados exactos y fechas fuera del panel; conserva una
   bitácora de cada fila. Los casi duplicados se marcan, pero no se eliminan del
   análisis principal.
2. **Preparación y panel:** proyecta a UTM 19S, asigna celdas de 400 m, fija la
   huella con las ventanas 1--9 y materializa los ceros de las 16 ventanas.
3. **EDA:** genera tablas de calidad, serie diaria, meses, categorías y conteos
   espaciales agregados. No exporta direcciones ni puntos exactos.
4. **Caracterización descriptiva:** compara DBSCAN con HDBSCAN, aplica
   simulaciones Monte Carlo bajo CSR y KDE, y contrasta asociaciones entre los
   grupos y variables temporales. Se usa permutación condicional con 9.999
   simulaciones si más del 20 % de las frecuencias esperadas es menor que 5 o
   alguna es menor que 1; en los demás casos se aplica chi-cuadrado de Pearson.
   Esta rama descriptiva no alimenta las etiquetas predictivas.
5. **Predicción:** crea rezagos, acumulados, actividad vecinal, contexto y
   DBSCAN histórico recalculado en cada origen. Compara regresión logística,
   Random Forest y LightGBM con cuatro líneas base mediante siete pliegues
   cronológicos y ajuste interno.
6. **Incertidumbre y sensibilidad:** estima intervalos por bloques espaciales,
   realiza Wilcoxon pareado y cuantifica cambios por resolución, umbral y
   composición de los registros.
7. **Salidas:** guarda CSV y fragmentos LaTeX, figuras, configuración y
   manifiesto con hash, versiones, parámetros y tiempos.

Si no se proporciona un polígono distrital oficial, se verifica el campo
`id_dist` y el rango geográfico, y el manifiesto declara esa limitación. El
contraste espacial usa el rectángulo envolvente observado en ese caso. La
puntuación de la ventana 17 es solo ilustrativa, pues no existen datos posteriores
para validarla.
