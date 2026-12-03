"""Reference joint angles from SOMA segment rotations, in DIAL's ground-truth schema.

Every joint angle is a coordinate of the OpenCap LabValidation model
(LaiUhlrich2022), read through that model's own rotation chain for the joint
(`dial.reference.table`): the Z-X-Y sequence of the pelvis, lumbar, hips and
shoulders with the model's signs (its left side mirrored), the knee's
flexion with its coupled rotations, the ankle and subtalar hinges, the elbow
hinge. The values are the model's raw coordinates, no sign changed, so trunk
"flexion" is lumbar_extension (positive leaning back) and pelvis "flexion" is
pelvis_tilt (negative tipping forward), as in the lab reference DIAL is
fitted to.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


# Hips' horizontal speed below which the direction of travel, and with it pelvis rotation, is undefined (m/s).
MIN_TRAVEL_SPEED = 0.2
# Half-width of the window over which the direction of travel is read (s).
TRAVEL_WINDOW_S = 0.1
# Gauss-Newton on a chain that is not a plain Euler sequence: step for the numeric slope (rad), iterations, stop.
_STEP = 1e-6
_ITERATIONS = 50
_SETTLED = 1e-12


def _coordinates(chain: list[dict]) -> list[str]:
    return list(dict.fromkeys(step["coordinate"] for step in chain))


def _euler(chain: list[dict]) -> tuple[str, list[float]] | None:
    """The chain as an intrinsic Euler sequence and a sign per step, or None when it is not a plain one."""
    if len(chain) != 3 or len(_coordinates(chain)) != 3:
        return None
    letters, signs = "", []
    for step in chain:
        axis, (slope, *rest) = np.asarray(step["axis"], float), step["polynomial"]
        index = int(np.argmax(np.abs(axis)))
        if len(rest) != 1 or rest[0] != 0.0 or abs(slope) != 1.0 or not np.isclose(abs(axis[index]), 1.0):
            return None
        letters += "XYZ"[index]
        signs.append(float(np.sign(axis[index]) * slope))
    return (letters, signs) if len(set(letters)) == 3 else None


def _chain(chain: list[dict], values: dict[str, np.ndarray]) -> Rotation:
    """The chain's rotation at coordinate values (name -> frames, radians)."""
    total = None
    for step in chain:
        angle = np.polyval(step["polynomial"], values[step["coordinate"]])
        turn = Rotation.from_rotvec(angle[:, None] * np.asarray(step["axis"], float))
        total = turn if total is None else total * turn
    return total


def chain_coordinates(chain: list[dict], relative: np.ndarray) -> dict[str, np.ndarray]:
    """The coordinates (name -> frames, degrees) at which a joint's chain best equals `relative` (frames x 3 x 3).

    A plain Euler chain is read exactly; any other (coupled rotations, tilted hinges) is solved in the least
    squares sense on the rotation left over, starting from each coordinate's share of the whole turn.
    """
    names = _coordinates(chain)
    measured = Rotation.from_matrix(relative)
    euler = _euler(chain)
    if euler is not None:
        letters, signs = euler
        angles = measured.as_euler(letters, degrees=True)
        return {step["coordinate"]: sign * angles[:, index]
                for index, (step, sign) in enumerate(zip(chain, signs))}
    whole = measured.as_rotvec()
    first = {name: next(step for step in chain if step["coordinate"] == name) for name in names}
    values = np.column_stack([whole @ np.asarray(first[name]["axis"], float) / first[name]["polynomial"][-2]
                              for name in names])

    def left_over(guess):
        return (_chain(chain, dict(zip(names, guess.T))).inv() * measured).as_rotvec()

    for _ in range(_ITERATIONS):
        residual = left_over(values)
        slopes = np.stack([(left_over(values + _STEP * np.eye(len(names))[index]) - residual) / _STEP
                           for index in range(len(names))], axis=-1)
        change = -(np.linalg.pinv(slopes) @ residual[..., None])[..., 0]
        values = values + change
        if np.max(np.abs(change)) < _SETTLED:
            break
    return {name: np.degrees(values[:, index]) for index, name in enumerate(names)}


def _travel_heading(hips: np.ndarray, rate: float, lab: np.ndarray) -> np.ndarray:
    """The direction of travel about the vertical (frames, degrees; NaN below MIN_TRAVEL_SPEED)."""
    step = max(1, int(round(TRAVEL_WINDOW_S * rate)))
    padded = np.pad(hips, ((step, step), (0, 0)), mode="edge")
    velocity = (padded[2 * step:] - padded[:-2 * step]) * rate / (2 * step)
    along, across = velocity @ lab[:, 0], velocity @ lab[:, 2]
    travel = np.degrees(np.arctan2(-across, along))
    return np.where(np.hypot(along, across) >= MIN_TRAVEL_SPEED, travel, np.nan)


def pelvis_angles(pelvis: np.ndarray, hips: np.ndarray, rate: float, up: np.ndarray, forward: np.ndarray,
                  row: dict) -> dict[str, np.ndarray]:
    """The pelvis's coordinates against a ground frame turned to the direction of travel.

    `pelvis`: frames x 3 x 3 ISB frame; `hips`: frames x 3 position of the Hips joint; `up`, `forward`: the
    world's up and any horizontal axis; `row`: the table's pelvis row. Where the body does not travel the ground
    is turned to the pelvis's own heading instead, and the rotation is NaN.
    """
    lab = np.column_stack([forward, up, np.cross(forward, up)])
    in_lab = lab.T @ pelvis
    own = Rotation.from_matrix(in_lab).as_euler("YZX", degrees=True)[:, 0]
    travel = _travel_heading(hips, rate, lab)
    heading = np.where(np.isfinite(travel), travel, own)
    ground = Rotation.from_euler("Y", heading[:, None], degrees=True).as_matrix()
    found = chain_coordinates(row["chain"], np.swapaxes(ground, -1, -2) @ in_lab)
    angles = {dof: found[coordinate] for dof, coordinate in row["dofs"].items()}
    angles["rotation"] = np.where(np.isfinite(travel), angles["rotation"], np.nan)
    return angles


def reference_angles(segments: list[str], worlds: np.ndarray, rate: float, table: dict | None = None,
                     up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0)) -> dict[str, dict[str, np.ndarray]]:
    """Every joint's reference angles (joint -> dof -> frames, degrees) of one SOMA body's clip.

    `segments`: the segment names in `worlds`' order; `worlds`: frames x segments x 4 x 4 (world, metres);
    `table`: the SOMA -> lab model lookup table (default: the shipped one, `dial.reference.table`).
    """
    if table is None:
        from dial.reference.table import soma_isb_table
        table = soma_isb_table()
    index = {str(name): position for position, name in enumerate(segments)}
    rotations = np.asarray(worlds, float)[..., :3, :3]

    def isb_frame(segment, turn):
        return rotations[:, index[segment]] @ np.asarray(turn, float)

    pelvis = table["pelvis"]
    hips = np.asarray(worlds, float)[:, index[pelvis["segment"]], :3, 3]
    found = {"pelvis": pelvis_angles(isb_frame(pelvis["segment"], pelvis["turn"]), hips, rate,
                                     np.asarray(up, float), np.asarray(forward, float), pelvis)}
    for joint, row in table["joints"].items():
        parent, child = isb_frame(row["parent"], row["parent_turn"]), isb_frame(row["child"], row["child_turn"])
        coordinates = chain_coordinates(row["chain"], np.swapaxes(parent, -1, -2) @ child)
        found[joint] = {dof: coordinates[coordinate] for dof, coordinate in row["dofs"].items()}
    return found


def as_gt_rows(angles: dict[str, dict[str, np.ndarray]], subject_id: int, sequence_id: str) -> pd.DataFrame:
    """The angles as DIAL's canonical ground-truth CSV rows (docs/calibrate.md), NaN frames left out."""
    parts = []
    for joint, dofs in angles.items():
        for dof, values in dofs.items():
            keep = np.isfinite(values)
            parts.append(pd.DataFrame({
                "subject_id": subject_id, "sequence_id": sequence_id,
                "frame_idx": np.flatnonzero(keep), "joint": joint, "dof": dof, "value_deg": values[keep]}))
    return pd.concat(parts, ignore_index=True)
