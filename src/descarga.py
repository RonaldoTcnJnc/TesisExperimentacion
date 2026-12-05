import hashlib
import shutil
from pathlib import Path
from typing import Final


GOOGLE_DRIVE_URL: Final[str] = "https://drive.google.com/uc?id={file_id}"


def sha256_file(path: Path) -> str:
    """Calcula el resumen SHA-256 de un archivo por bloques."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dataset(
    root: Path,
    relative_path: str | Path,
    file_id: str,
    expected_sha256: str | None = None,
) -> tuple[Path, bool]:
    """Verifica el CSV local o lo descarga desde Drive y valida su integridad."""
    destination = root / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        if expected_sha256:
            file_hash = sha256_file(destination)
            if file_hash != expected_sha256:
                raise RuntimeError(
                    f"La copia local tiene hash {file_hash}, pero se esperaba {expected_sha256}"
                )
        return destination, False

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "Falta gdown. Instálalo con: python -m pip install gdown"
        ) from exc

    url = GOOGLE_DRIVE_URL.format(file_id=file_id)
    temporary = destination.with_suffix(destination.suffix + ".download")

    downloaded = gdown.download(url=url, output=str(temporary), quiet=False)
    if downloaded is None:
        raise RuntimeError("No fue posible descargar el dataset desde Google Drive")

    downloaded_path = Path(downloaded)
    if not downloaded_path.is_file() or downloaded_path.stat().st_size == 0:
        raise RuntimeError("La descarga quedó vacía o no se encontró")

    if expected_sha256:
        file_hash = sha256_file(downloaded_path)
        if file_hash != expected_sha256:
            raise RuntimeError(
                f"El hash del archivo descargado ({file_hash}) "
                f"no coincide con el esperado ({expected_sha256})"
            )

    shutil.move(str(downloaded_path), str(destination))
    return destination, True
