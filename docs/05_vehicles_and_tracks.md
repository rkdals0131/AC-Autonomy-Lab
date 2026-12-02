# Vehicles & Tracks Reference

Generated automatically by `research/extract_plant_params.py` from the unpacked `data/` folders of locally installed Assetto Corsa cars and the FSK 2026 track JSON files.
The cars are third-party mods; their files are not part of this repository and the values below are derived parameters for research (authors and licences: [SOURCES.md](../SOURCES.md)).
For detailed MPC/control plant modeling parameters (inertia, steering, tire model, powertrain, brakes, aerodynamics), see [06_vehicle_plant_parameters.md](06_vehicle_plant_parameters.md).

## Installed FSK Formula Student Vehicles (10 Cars)

| Car ID | Name | Source | Drive | Gears | Mass (kg) | Wheelbase (m) | Track F/R (m) | CG F-frac | Steer Lock / Ratio | Max Wheel Steer | Tyre R (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m17c` | M17c | `data/` | `RWD` | 6 | 275.0 | 1.550 | 1.100 / 1.100 | 0.400 | 120° / 5.00 | 24.0° | 0.2200 |
| `ucm_2016` | UCM 2016 FSAE | `data/` | `RWD+ERS` | 1 | 288.0 | 1.550 | 1.100 / 1.100 | 0.483 | 105° / 4.70 | 22.3° | 0.2324 |
| `madformulateam_mft01` | MAD Formula Team MFT01 | `data/` | `RWD` | 6 | 332.0 | 1.535 | 1.170 / 1.170 | 0.450 | 100° / -4.10 | 24.4° | 0.2286 |
| `madformulateam_mft01_evo` | MAD Formula Team MFT01 EVO | `data/` | `RWD` | 6 | 332.0 | 1.535 | 1.170 / 1.170 | 0.450 | 100° / -4.10 | 24.4° | 0.2286 |
| `madformulateam_mft01_fsgp` | MAD Formula Team MFT01 FSGP | `data/` | `RWD` | 6 | 332.0 | 1.535 | 1.170 / 1.170 | 0.450 | 100° / -4.10 | 24.4° | 0.2286 |
| `madformulateam_mft02` | MAD Formula Team MFT02 | `data/` | `RWD` | 6 | 307.0 | 1.545 | 1.170 / 1.170 | 0.450 | 150° / 4.95 | 30.3° | 0.2286 |
| `madformulateam_mft02_evo` | MAD Formula Team MFT02 EVO | `data/` | `RWD` | 6 | 307.0 | 1.545 | 1.170 / 1.170 | 0.450 | 150° / 4.95 | 30.3° | 0.2286 |
| `madformulateam_mft02_hy` | MAD Formula Team MFT02 Hybrid | `data/` | `RWD+ERS` | 6 | 307.0 | 1.545 | 1.170 / 1.170 | 0.450 | 150° / 4.95 | 30.3° | 0.2286 |
| `madformulateam_mftc3` | MAD Formula Team MFT C3 | `data/` | `RWD` | 6 | 318.0 | 1.580 | 1.170 / 1.170 | 0.462 | 100° / -4.10 | 24.4° | 0.2286 |
| `madformulateam_mftc3_evo` | MAD Formula Team MFT C3 EVO | `data/` | `RWD` | 6 | 318.0 | 1.580 | 1.170 / 1.170 | 0.462 | 100° / -4.10 | 24.4° | 0.2286 |

## FSK 2026 Tracks (RTK Survey GT)

| Track | Length (m) | Closed | Cones | Breakdown | Projection Origin (`lat0`, `lng0`) |
| --- | --- | --- | --- | --- | --- |
| `FSK 2026 Endurance` (`FSK-2026-Endurance.json`) | 870.1 | `True` | 373 | center:21, left:155, right:197 | `35.2921599, 126.5745132` |
| `FSK 2026 Skidpad` (`FSK-2026-Skidpad.json`) | 252.4 | `False` | 88 | center:2, left:44, right:42 | `35.2922852, 126.5743714` |

## Coordinate Convention (Verified against `fast_lane.ai`)

- Assetto Corsa world `(X_ac, Y_ac, Z_ac)` is right-handed `(East, Up, South)`.
- ROS 2 `world` frame (ENU) matches `FSK-2026-*.json` `(x, y, z)` exactly:
  - `x_enu = +X_ac`, `y_enu = -Z_ac`, `z_enu = +Y_ac`
  - `lat = lat0 + y_enu / mlat`, `lng = lng0 + x_enu / mlng`
- Vehicle `base_link` is the nominal ground point beneath the rear-axle center (`+x` forward, `+y` left, `+z` up).
