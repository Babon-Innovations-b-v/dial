"""Calibration mapping schema for clinical-angle extraction.

For each (joint, DOF) pair the mapping carries a small set of fields
that fully describe how the runtime should turn a per-joint rotation
matrix into a clinical-convention angle: decomposition order, axes
(optional), per-component sign and offset, and per-component linear
weights for the final projection step. The extraction in `extract.py`
applies these uniformly to every joint, with no joint-type dispatch.

Schema (in JSON form):

    {
      "method": "dial-v1",
      "fit_source": "...",
      "fit_date": "YYYY-MM-DD",
      "joints": {
        "hip_R": {
          "order": "xyz",
          "lock_threshold": 0.05,
          "dofs": [
            {"name": "rotation",  "component_index": 0, "sign": +1, "offset":  4.275, "informational": false},
            {"name": "adduction", "component_index": 1, "sign": +1, "offset":  1.466, "informational": false},
            {"name": "flexion",   "component_index": 2, "sign": -1, "offset": 11.802, "informational": false}
          ]
        },
        ...
      }
    }

For 1-DOF joints (knee, elbow), `dofs` has one entry with
`informational: false` (the clinical DOF) and two entries with
`informational: true` carrying the off-axis components, retained as
quality-signal channels.

For pelvis, the transverse-rotation DOF carries `source: "com_yaw"`,
indicating that channel is replaced by `pelvis_transverse_rotation_from_yaw`
(COM velocity vs heading-stripped pelvis-forward) at extraction time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


_VALID_ORDERS = frozenset({
    "xyz", "xzy", "yxz", "yzx", "zxy", "zyx",
})


@dataclass
class DOFEntry:
    """One clinical DOF's mapping fields.

    Two equivalent calibration forms are supported:

    * **Scalar (legacy)**: `PRED = scale · sign · raw[component_index] + offset`.
      `scale` (default 1.0) closes the residual amplitude mismatch left
      after Phase 2 axis refinement.

    * **Vector (matrix-Phase-3)**: `PRED = weights · raw_3vec + offset`.
      `weights` is a 3-tuple `(w0, w1, w2)` that linearly combines all
      three Cardan output channels into the clinical DOF. Replaces the
      `scale · sign · raw[component_index]` term when present.

    When `weights` is set the vector form takes priority; the legacy
    scalar fields are kept for the calibration-table audit trail and
    for human-readable inspection (their values are derived from the
    dominant weight component). Calibration tables written before the
    matrix-form upgrade omit `weights` and the extractor falls back to
    the scalar form transparently.
    """

    name: str
    component_index: int
    sign: int
    offset: float
    informational: bool = False
    source: str | None = None  # "com_yaw" for pelvis transverse rotation
    fit_r: float | None = None  # informational: Pearson r at fit time
    scale: float = 1.0  # legacy: PRED = scale · sign · raw + offset
    weights: tuple[float, float, float] | None = None  # matrix-form

    def __post_init__(self) -> None:
        if self.component_index not in (0, 1, 2):
            raise ValueError(
                f"DOFEntry {self.name!r}: component_index must be 0/1/2, "
                f"got {self.component_index}"
            )
        if self.sign not in (-1, 1):
            raise ValueError(
                f"DOFEntry {self.name!r}: sign must be ±1, got {self.sign}"
            )
        if not (1e-6 < self.scale < 50.0):
            raise ValueError(
                f"DOFEntry {self.name!r}: scale {self.scale} outside sane "
                f"range (1e-6, 50)"
            )
        if self.weights is not None:
            if len(self.weights) != 3:
                raise ValueError(
                    f"DOFEntry {self.name!r}: weights must be a 3-tuple; "
                    f"got length {len(self.weights)}"
                )
            self.weights = tuple(float(w) for w in self.weights)
            norm = sum(w * w for w in self.weights) ** 0.5
            if norm > 50.0 or norm < 1e-6:
                raise ValueError(
                    f"DOFEntry {self.name!r}: weights norm {norm:.3f} "
                    f"outside sane range (1e-6, 50)"
                )


@dataclass
class JointMapping:
    """Patent-aligned mapping for one joint.

    `axes` (optional): three unit vectors `[[ax,ay,az],
    [bx,by,bz], [cx,cy,cz]]` parameterising a continuous-axis Cardan
    decomposition (`R = exp(α·[e1]×)·exp(β·[e2]×)·exp(γ·[e3]×)`). When
    absent the extractor uses fixed body-frame Cardan via `order`
    (back-compat). When present the extractor uses
    `decompose_custom_axes` and `order` is informational only — it
    documents which body-frame ordering Phase 1 picked before Phase 2
    refinement.
    """

    order: str
    dofs: list[DOFEntry]
    lock_threshold: float = 0.05
    axes: list[list[float]] | None = None
    # "cardan" (`decompose_custom_axes`: three-axis Cardan on e1/e2/e3) or
    # "swing_twist" (`decompose_swing_twist`: e1 = twist axis, swing projected
    # onto e2/e3). Swing-twist is config-independent for ball joints (no
    # cross-DOF over-swing) and is used for every joint in the shipped
    # calibration. Defaults to cardan for back-compat with older tables.
    decomposition: str = "cardan"

    def __post_init__(self) -> None:
        self.order = self.order.lower()
        if self.decomposition not in ("cardan", "swing_twist"):
            raise ValueError(
                f"JointMapping decomposition must be 'cardan' or 'swing_twist', "
                f"got {self.decomposition!r}"
            )
        if self.order not in _VALID_ORDERS:
            raise ValueError(
                f"JointMapping order must be one of {sorted(_VALID_ORDERS)}, "
                f"got {self.order!r}"
            )
        if len(self.dofs) != 3:
            raise ValueError(
                f"JointMapping must have exactly 3 DOFs (one per Cardan "
                f"output index); got {len(self.dofs)}"
            )
        indices = sorted(d.component_index for d in self.dofs)
        if indices != [0, 1, 2]:
            raise ValueError(
                f"JointMapping component_index values must be {{0,1,2}} "
                f"exactly; got {indices}"
            )
        if self.axes is not None:
            if len(self.axes) != 3:
                raise ValueError(
                    f"JointMapping.axes must have exactly 3 unit vectors; "
                    f"got {len(self.axes)}"
                )
            for i, vec in enumerate(self.axes):
                if len(vec) != 3:
                    raise ValueError(
                        f"JointMapping.axes[{i}] must have length 3; "
                        f"got {len(vec)}"
                    )
                norm = sum(c * c for c in vec) ** 0.5
                if not (0.99 < norm < 1.01):
                    raise ValueError(
                        f"JointMapping.axes[{i}] must be a unit vector; "
                        f"norm={norm:.4f}"
                    )

    def dof_at(self, component_index: int) -> DOFEntry:
        """Return the DOFEntry whose component_index matches."""
        for dof in self.dofs:
            if dof.component_index == component_index:
                return dof
        raise KeyError(f"no DOF with component_index={component_index}")


@dataclass
class Mapping:
    """Complete calibration mapping covering all joints."""

    method: str = "dial-v1"
    fit_source: str = ""
    fit_date: str = ""
    joints: dict[str, JointMapping] = field(default_factory=dict)
    fit_history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for joint_name, joint_mapping in self.joints.items():
            if not isinstance(joint_mapping, JointMapping):
                raise TypeError(
                    f"joint {joint_name!r}: expected JointMapping, "
                    f"got {type(joint_mapping).__name__}"
                )


def load_mapping(path: Path | None = None) -> Mapping:
    """Load and validate a mapping from a JSON file.

    With no path, returns the shipped default calibration (the same one
    `load_calibration()` returns). Pass a path to load a custom mapping.
    """
    if path is None:
        from .calibrations import load_calibration
        return load_calibration()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mapping JSON not found: {path}")
    data = json.loads(path.read_text())
    return _from_json(data)


def save_mapping(mapping: Mapping, path: Path) -> None:
    """Write mapping to JSON, validating before write."""
    validate_mapping(mapping)
    payload = _to_json(mapping)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def validate_mapping(mapping: Mapping) -> None:
    """Re-run schema invariants. Raises on violation.

    Dataclass `__post_init__` already validates each piece; this
    re-runs over the full structure (cheap; useful as a gate before
    save).
    """
    if not isinstance(mapping, Mapping):
        raise TypeError(f"expected Mapping, got {type(mapping).__name__}")
    # `movalytics-v1` is the same format under the project's former name.
    if mapping.method not in ("dial-v1", "movalytics-v1"):
        raise ValueError(
            f"unsupported method {mapping.method!r}; expected 'dial-v1'"
        )
    for joint_name, jm in mapping.joints.items():
        # Re-trigger JointMapping invariants.
        JointMapping(order=jm.order, dofs=list(jm.dofs),
                     lock_threshold=jm.lock_threshold, axes=jm.axes,
                     decomposition=jm.decomposition)
        for dof in jm.dofs:
            DOFEntry(**asdict(dof))


def _from_json(data: dict) -> Mapping:
    joints: dict[str, JointMapping] = {}
    for joint_name, entry in data.get("joints", {}).items():
        dofs = [
            DOFEntry(
                name=d["name"],
                component_index=int(d["component_index"]),
                sign=int(d["sign"]),
                offset=float(d["offset"]),
                informational=bool(d.get("informational", False)),
                source=d.get("source"),
                fit_r=(None if d.get("fit_r") is None else float(d["fit_r"])),
                scale=float(d.get("scale", 1.0)),
                weights=(tuple(float(w) for w in d["weights"])
                          if d.get("weights") is not None else None),
            )
            for d in entry["dofs"]
        ]
        raw_axes = entry.get("axes")
        axes = (
            [[float(c) for c in vec] for vec in raw_axes]
            if raw_axes is not None
            else None
        )
        joints[joint_name] = JointMapping(
            order=entry["order"],
            dofs=dofs,
            lock_threshold=float(entry.get("lock_threshold", 0.05)),
            axes=axes,
            decomposition=entry.get("decomposition", "cardan"),
        )
    return Mapping(
        method=data.get("method", "dial-v1"),
        fit_source=data.get("fit_source", ""),
        fit_date=data.get("fit_date", ""),
        joints=joints,
        fit_history=list(data.get("fit_history", [])),
    )


def _to_json(mapping: Mapping) -> dict:
    return {
        "method": mapping.method,
        "fit_source": mapping.fit_source,
        "fit_date": mapping.fit_date,
        "joints": {
            joint_name: {
                "order": jm.order,
                "decomposition": jm.decomposition,
                "lock_threshold": jm.lock_threshold,
                **({"axes": jm.axes} if jm.axes is not None else {}),
                "dofs": [
                    {
                        "name": d.name,
                        "component_index": d.component_index,
                        "sign": d.sign,
                        "offset": d.offset,
                        "informational": d.informational,
                        **({"source": d.source} if d.source is not None else {}),
                        **({"fit_r": d.fit_r} if d.fit_r is not None else {}),
                        **({"scale": d.scale} if d.scale != 1.0 else {}),
                        **({"weights": list(d.weights)}
                            if d.weights is not None else {}),
                    }
                    for d in jm.dofs
                ],
            }
            for joint_name, jm in mapping.joints.items()
        },
        "fit_history": list(mapping.fit_history),
    }
