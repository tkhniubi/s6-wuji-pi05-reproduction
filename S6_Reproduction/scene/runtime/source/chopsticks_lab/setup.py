"""Build metadata for the local Isaac Lab extension."""

from __future__ import annotations

from pathlib import Path
import tomllib

from setuptools import find_packages, setup


EXTENSION_ROOT = Path(__file__).resolve().parent
with (EXTENSION_ROOT / "config" / "extension.toml").open("rb") as stream:
    EXTENSION_METADATA = tomllib.load(stream)["package"]


setup(
    name="chopsticks_lab",
    version=EXTENSION_METADATA["version"],
    description=EXTENSION_METADATA["description"],
    author=EXTENSION_METADATA["author"],
    maintainer=EXTENSION_METADATA["maintainer"],
    url=EXTENSION_METADATA["repository"],
    license="Proprietary",
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.11,<3.12",
    install_requires=[],
    zip_safe=False,
)

