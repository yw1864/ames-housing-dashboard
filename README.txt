AMES HOUSING ANALYTICS - TEAM 09
Updated against house-price-regression-team9-main(2).zip (December 3, 2026).

CONTENTS
app.py                 Streamlit dashboard
requirements.txt       Runtime dependencies
data/                 Required CSVs, images, and recorded protocol evidence
verify_results.py      Integrity and arithmetic checks; no model fitting
VALIDATION.txt         Validation record for this delivery

Keep app.py and the entire data folder together. Replacing app.py alone is not
sufficient: Final Holdout needs the new data/D folder, and the updated Task A
and Task B pages need the added evidence tables.

RUN LOCALLY (Windows / macOS / Linux)
1. Extract the full Ames_Dashboard folder.
2. Open a terminal in that folder.
3. Run:
   python -m pip install -r requirements.txt
   python -m streamlit run app.py --server.port=8504
4. Open http://localhost:8504

THONNY (Windows)
Open app.py in Thonny. In the Shell, run these lines one at a time:

import sys, subprocess
from pathlib import Path
dashboard_dir = Path(r'C:\Users\YuShan\Desktop\Ames_Dashboard')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(dashboard_dir / 'requirements.txt')], check=True)
dashboard_process = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', str(dashboard_dir / 'app.py'), '--server.port=8504'])

Adjust dashboard_dir to the extracted folder. Open http://localhost:8504.
Stop an older dashboard first if port 8504 is already in use.

STREAMLIT COMMUNITY CLOUD / GITHUB
Upload app.py, requirements.txt, and the entire data folder into the dashboard
repository. Keep data next to app.py. Select app.py as the main file (or its
actual folder-relative path if using a subfolder). Preserve other project
files. This package is ready to upload; packaging does not push to GitHub or
change the live Streamlit site.

WHAT CHANGED
- Preserved the original Streamlit title, sidebar navigation, wide layout,
  interactive metrics, diagnostic model selector, and original figure menus.
- Added Final Holdout using completed recorded Task D evidence.
- Overview can switch between 1,168-sale development OOF and 292-sale holdout.
- Added holdout score intervals, planned paired differences, development versus
  holdout comparison, and relative-error coverage counts.
- Updated Task A feature evidence and Task B selection explanations.
- Feature stability includes BsmtExposure at zero and distinguishes mandatory
  baseline predictors from freely selected additions.
- Tables default to 18 px, adjustable from 16 to 22 px. Important result tables
  also offer sorting and CSV download in an expander.
- Conclusion follows the latest GitHub blog: expanded OLS improves on baseline;
  GAM leads point estimates but its added advantage is not established.

EVIDENCE AND SCOPE
The authoritative update source is the uploaded latest GitHub ZIP. Its Task D
evaluation_status.json records a completed final assessment on the original
292 holdout sales. Task A/B/C development-only protocol fields describe those
tasks; the separate completed Task D assessment is now displayed explicitly.

Final holdout log-RMSE / MAE:
Baseline OLS   0.2102 / $26,566
Expanded OLS   0.1702 / $20,377
Ridge          0.1696 / $20,380
Random forest  0.1620 / $20,082
GAM            0.1600 / $19,597

Primary comparison: Expanded minus Baseline
log-RMSE difference -0.040091, 95% interval [-0.056007, -0.023792]
MAE difference -$6,188.68, 95% interval [-$8,672.00, -$3,835.04]

Secondary comparison: GAM minus Expanded
log-RMSE difference -0.010191, 95% interval [-0.024243, +0.000783]
MAE difference -$780.04, 95% interval [-$2,522.96, +$659.19]

Holdout bootstrap: 5,000 fixed-prediction paired house resamples.
Development bootstrap: 10,000 fixed-OOF-prediction paired row resamples.
Intervals omit refitting and full feature-selection uncertainty.

Development scatterplots reuse original saved OOF predictions. Their five
models' metrics and shared IDs/folds are checked against the latest tables.
Holdout views use aggregate tables only; no row-level holdout predictions are
included or synthesized. The app has no fitting, tuning, or prediction pipeline.

data/source_manifest.json records source paths and SHA-256 hashes for every
bundled evidence file. Original figures remain accessible for continuity;
latest Task A evidence has separate charts and tables. Latest blog figures are
also bundled under data/figures.

CHECK RESULTS
python verify_results.py

This verifies saved evidence and arithmetic. It does not recompute holdout
performance from raw sales or rerun the original independent audit. The source
independent_validation.json is a retained prior audit record.

Research blog:
https://zwc20011017-cloud.github.io/house-price-regression-team9/
