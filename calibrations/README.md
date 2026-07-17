# Calibrations

Pre-fitted calibration tables shipped with Movalytics. Each `<name>.json`
file is a `Mapping` (schema in
[`src/movalytics/mapping.py`](../src/movalytics/mapping.py)) for one
(body model, skeleton convention, validation cohort) triple.

Load by short name:

```python
from movalytics import list_calibrations, load_calibration

print(list_calibrations())
# → ['mhr_sam3dbody_v1', 'soma_gemx_v14']

mapping = load_calibration("soma_gemx_v14")
```

Or from the CLI:

```bash
movalytics list-calibrations
movalytics extract input.npz --calibration soma_gemx_v14
```

## Registered calibrations

| Name | Body model | Skeleton | Validation cohort | Paper |
|---|---|---|---|---|
| `soma_gemx_v14` | GEM-X | SOMA | OpenCap LabValidation (9 subj) | Kardolus et al. 2026, Appendix A |
| `mhr_sam3dbody_v1` | SAM 3D Body | MHR | OpenCap LabValidation (9 subj) | Kardolus et al. 2026, Appendix C |

## Adding a new calibration

1. Fit a calibration on your cohort:
   ```bash
   movalytics calibrate validation_data/ --output my_calibration.json
   ```
2. Verify it: re-run `loso` + `validate` against your bundle.
3. Pick a short name following the convention
   `<skeleton>_<estimator>_<version>` (lowercase, snake_case).
4. Drop the JSON into this directory and submit a pull request with
   the resulting LOSO report + Table 1 numbers.

## Schema

Each calibration file is a JSON object with fields:

```jsonc
{
  "method": "movalytics-v1",     // schema version
  "fit_source": "…",             // human-readable description
  "fit_date": "YYYY-MM-DD",
  "joints": {
    "hip_R": {
      "order": "xyz",            // axis ordering (Phase 1)
      "axes": [[…], […], […]],   // three unit vectors (Phase 2)
      "lock_threshold": 0.05,
      "dofs": [
        { "name": "flexion",   "component_index": 2, "sign": -1,
          "offset": 11.76, "weights": [0.089, -0.009, 1.042],
          "informational": false },
        …
      ]
    },
    …
  }
}
```

See `docs/calibrate.md` for the bundle format and the calibration
tables, and `docs/reproduce_paper.md` for the full reproduce-from-
scratch walkthrough.
