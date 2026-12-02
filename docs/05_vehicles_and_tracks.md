# Vehicles & Tracks Reference

Generated automatically by `research/acd_inspect.py` from installed Assetto Corsa content and FSK 2026 RTK survey JSON files.

## Installed FSK Formula Student Vehicles

| Car ID | Name | Source | Drive | Gears | Mass (kg) | Wheelbase (m) | Track F/R (m) | CG Loc | Steer Lock (deg) | Steer Ratio | Tyre R F/R (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m17c` | M17c | `data/` | `RWD` | 6 | 275.0 | 1.550 | 1.100 / 1.100 | 0.40 | 120.0 | 5.00 | 0.220 / 0.220 |
| `ucm_2016` | UCM 2016 FSAE | `data.acd (encrypted/custom)` | `-` | - | - | - | - / - | - | - | - | - / - |
| `madformulateam_mftc3` | MAD Formula Team MFT C3 | `data.acd (encrypted/custom)` | `-` | - | - | - | - / - | - | - | - | - / - |
| `madformulateam_mft01` | MAD Formula Team MFT01 | `data.acd (encrypted/custom)` | `-` | - | - | - | - / - | - | - | - | - / - |
| `madformulateam_mft02` | MAD Formula Team MFT02 | `data.acd (encrypted/custom)` | `-` | - | - | - | - / - | - | - | - | - / - |

### Gear Ratios & Notes

- **`m17c`**: `FINAL=2.1944`, `GEARS=[2.500, 1.755, 1.330, 1.095, 0.957, 0.870]`, `INERTIA=0.4,0.3,0.75`, `GRAPHICS_OFFSET=0,-0.308,0`
- **`ucm_2016`**: `FINAL=-`, `GEARS=[]`, `INERTIA=-`, `GRAPHICS_OFFSET=-`
- **`madformulateam_mftc3`**: `FINAL=-`, `GEARS=[]`, `INERTIA=-`, `GRAPHICS_OFFSET=-`
- **`madformulateam_mft01`**: `FINAL=-`, `GEARS=[]`, `INERTIA=-`, `GRAPHICS_OFFSET=-`
- **`madformulateam_mft02`**: `FINAL=-`, `GEARS=[]`, `INERTIA=-`, `GRAPHICS_OFFSET=-`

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
