"""Make the raw UCI files available and check them against the DVC checksums.

Usage: ``python -m carereturn.orchestration.ingest``.
"""

from __future__ import annotations

import logging
import tempfile
import zipfile
from pathlib import Path

import requests
import yaml

from carereturn import config
from carereturn.models.tracking import file_md5

LOGGER = logging.getLogger(__name__)

RAW_FILES = (config.RAW_DATA_FILE.name, config.RAW_MAPPING_FILE.name)


def expected_md5(name: str, dvc_dir: Path = config.RAW_DIR) -> str:
    """Read the checksum recorded in ``<name>.dvc``."""
    content = yaml.safe_load((dvc_dir / f"{name}.dvc").read_text(encoding="utf-8"))
    return str(content["outs"][0]["md5"])


def download_raw(raw_dir: Path, url: str = config.UCI_ZIP_URL) -> None:
    """Download the public UCI zip and extract only the two expected members."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "uci.zip"
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with open(archive, "wb") as handle:
                for chunk in response.iter_content(1 << 20):
                    handle.write(chunk)
        with zipfile.ZipFile(archive) as bundle:
            members = {Path(member).name: member for member in bundle.namelist()}
            for name in RAW_FILES:
                (raw_dir / name).write_bytes(bundle.read(members[name]))


def ensure_raw(raw_dir: Path = config.RAW_DIR, dvc_dir: Path = config.RAW_DIR) -> dict[str, str]:
    """Download the raw files if absent, then verify their MD5 checksums.

    Returns:
        File name to verified MD5.

    Raises:
        ValueError: If a file does not match the checksum tracked by DVC.

    """
    if not all((raw_dir / name).is_file() for name in RAW_FILES):
        LOGGER.info("Raw files missing in %s, downloading from UCI", raw_dir)
        download_raw(raw_dir)
    checksums = {}
    for name in RAW_FILES:
        actual, expected = file_md5(raw_dir / name), expected_md5(name, dvc_dir)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        checksums[name] = actual
        LOGGER.info("Verified %s md5=%s", name, actual)
    return checksums


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_raw()
