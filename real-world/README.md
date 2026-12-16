# Real-world test: Eaton fire, Altadena, January 2025

`eaton.py` runs the browser model on Maxar open-data images of the Eaton fire (WorldView-3, 1 and 14 January 2025) over 3 × 2 km of central Altadena, exactly as the page does, and scores it against CAL FIRE's damage inspections (DINS 2025 Eaton public view, 3,633 structures). Results: `eaton_result.json`. Picture: `eaton-check.jpg` (before on the left; after with the model's levels, CAL FIRE's inspections as rings: white destroyed, black undamaged, blue partly damaged).

The script expects the Maxar catalogue listing (`la.json`) and the inspection points (`dins.json`) beside it; both come from public endpoints (the Maxar open-data STAC catalogue on AWS, and CAL FIRE's ArcGIS feature service `DINS_2025_Eaton_Public_View`). Imagery: Maxar Open Data Program, CC BY-NC 4.0.
