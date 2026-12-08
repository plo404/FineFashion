from __future__ import annotations

import importlib
import importlib.util
import sys

from .config import SOURCE_ADAPTER


PACKAGE_NAME = "mcl_frozen_source_advanced_core"


def _install_alias_package() -> None:
    if PACKAGE_NAME in sys.modules:
        return
    package_dir = SOURCE_ADAPTER / "advanced_core"
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load frozen source package from {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)


def source_module(name: str):
    _install_alias_package()
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")

