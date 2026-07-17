"""Model registry — pre-fitted calibration tables shipped with Movalytics.

Each calibration is a `Mapping` JSON file in `calibrations/` at the repo root. A
model encodes the calibration for one (body model + skeleton + cohort)
triple — for example `soma_gemx_v14` is the SOMA skeleton convention
calibrated on the OpenCap LabValidation cohort using GEM-X as the
body-model estimator.

The registry is the seam between "pick a calibration" and "apply it"; the
public surface is two functions:

  list_calibrations()         -> ['soma_gemx_v14', ...]
  load_calibration(name)      -> Mapping
  DEFAULT_CALIBRATION          # the calibration `extract_clinical_angles` uses
                         # when no `mapping` argument is supplied.

For custom calibrations on disk, use `movalytics.mapping.load_mapping`
directly with a file path.
"""
from __future__ import annotations

from pathlib import Path

from movalytics.mapping import Mapping, load_mapping


DEFAULT_CALIBRATION = "soma_gemx_v14"


def _calibrations_dir() -> Path:
    """Locate the registered calibrations directory.

    Two layouts supported:

    - **Source checkout**: `calibrations/` at the repo root, alongside
      `src/`. This is where new calibrations are added.
    - **Installed wheel**: `movalytics/_calibrations/` inside the installed
      package (the wheel build copies `calibrations/` here, see
      `pyproject.toml`).
    """
    here = Path(__file__).resolve()
    # Source-checkout layout first.
    src_layout = here.parents[2] / "calibrations"
    if src_layout.is_dir() and any(src_layout.glob("*.json")):
        return src_layout
    # Installed-wheel layout.
    wheel_layout = here.parent / "_calibrations"
    if wheel_layout.is_dir() and any(wheel_layout.glob("*.json")):
        return wheel_layout
    raise FileNotFoundError(
        f"calibrations/ directory not found; looked at {src_layout} and {wheel_layout}"
    )


def list_calibrations() -> list[str]:
    """All registered calibration names (short names, no `.json` extension)."""
    return sorted(p.stem for p in _calibrations_dir().glob("*.json"))


def load_calibration(name: str = DEFAULT_CALIBRATION) -> Mapping:
    """Load a registered calibration by short name.

    Raises `FileNotFoundError` with the list of available models if the
    name doesn't resolve.
    """
    path = _calibrations_dir() / f"{name}.json"
    if not path.exists():
        available = ", ".join(list_calibrations()) or "(none)"
        raise FileNotFoundError(
            f"calibration {name!r} not found in {_calibrations_dir()}. "
            f"Available: {available}"
        )
    return load_mapping(path)
