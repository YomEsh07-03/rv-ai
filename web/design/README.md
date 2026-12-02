# R.V AI Design Kit & Jobs Map

Built by combining **Cinematic UI 2.0 (`app-mode`)** with **Agentic Awesome Skills (`ui-design`, `design-system`, `better-accessibility`)**.

## 1. Jobs Map

| Operator Job | Route | Screen's One Question | Primary Action |
| :--- | :--- | :--- | :--- |
| Triage highest-risk road corridors on shift start | `#/` (`Corridor Command`) | Which Pune–Alandi road segment risks a `<24h` SLA breach right now? | `Dispatch Crew Now` / `Inspect New Road Frame` |
| Inspect dashcam or smartphone frames for road distress | `#/studio` (`Optical Studio`) | Are bystander faces/plates masked and what is the defect's exact HPI score? | `Log Top Defect to Municipal Ledger` |
| Filter, batch-dispatch, and reconcile municipal repairs | `#/queue` (`Dispatch Ledger`) | Which logged defects await dispatch or completion sign-off? | `Dispatch Selected` / `Export Municipal CSV` |
| Audit architecture, HPI math, and MITAOE module ownership | `#/system` (`System & Team`) | How is HPI computed and which local GPU/models execute each stage? | Inspect live telemetry & team ledger |

## 2. Three-File Kit Architecture

- `tokens.css`: Every raw colour (paired OKLCH ramps for light & dark), type step, spacing step, concentric corner radius (`4px`, `6px`, `8px`, `10px`, `999px`), control height, duration, and z-index layer.
- `kit.css`: Reusable UI primitives referencing tokens exclusively. Buttons take `8px` (`--radius-md`) corners; status badges take `--radius-pill` with uniform `500` weight and shape glyphs (`●`, `▲`, `◆`).
- Fixed-dark optical surfaces: `.curtain-viewport`, `.loupe-viewport`, and `.triptych-frame` hold `--stage-bg` across both themes because road asphalt photography requires a dark neutral light-table frame.
