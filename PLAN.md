# PLAN.md

# NYC Taxi Autoencoder Demo — Implementation Plan for Coding Agent

## 1. Project goal

Build a **local web app demo** for a lecture on **nonlinear dimensionality reduction**.

The app should let a student:

1. load a manageable subset of **NYC Yellow Taxi trip data**,
2. choose which features to include,
3. preprocess the selected features,
4. train a **2D bottleneck autoencoder** from the web interface,
5. visualize every trip as a point in the learned 2D latent space,
6. inspect each trip by hover / click,
7. zoom and brush-select regions,
8. color points by a chosen attribute,
9. compare with a **PCA baseline**, and
10. re-run experiments with different hyperparameters.

This project is intended for:
- local development in **VS Code**,
- demoing via `localhost`,
- clear code organization,
- strong resume / GitHub value,
- pedagogical clarity rather than enterprise-scale distributed training.

---

## 2. Non-negotiable product requirements

The coding agent must satisfy all of the following:

### Core UX
- The app runs locally on `localhost`.
- The UI allows feature selection before training.
- The UI allows changing hyperparameters from the browser.
- The UI can launch training without editing code.
- The UI displays a 2D scatter plot of the latent representation.
- Hovering or clicking a point shows trip details.
- The user can zoom, pan, and region-select points.
- The user can color points by a selected attribute.
- The app supports at least one saved default dataset subset so the demo works immediately.

### ML requirements
- Main model: **autoencoder with 2D bottleneck**.
- Baseline model: **PCA to 2D**.
- Training uses **train / validation split**.
- Reconstruction loss and validation loss are tracked.
- The backend persists trained artifacts so the user can reload results without retraining every time.

### Engineering requirements
- The project must be easy to run from scratch.
- The repo must include `README.md`, `.env.example`, and reproducible setup steps.
- The code must be modular enough that a recruiter or instructor can inspect it quickly.
- The app must fail gracefully when the user selects an invalid configuration.
- The app must avoid trying to load the entire 2023 dataset into the browser.

---

## 3. Recommended architecture

Use this stack unless a hard blocker appears.

### App framework
- **Streamlit** for the local web UI
- Plotting: **Plotly** with WebGL-backed scatter where possible
- Session/state: Streamlit session state
- Caching: `st.cache_data` and `st.cache_resource` used carefully

### ML / backend
- **Python** end-to-end rather than splitting frontend/backend early
- Data handling: **Polars** preferred, pandas acceptable
- Numeric preprocessing: **scikit-learn**
- ML training: **PyTorch**
- Optional training structure: **PyTorch Lightning** only if it improves code clarity after MVP
- File format: **Parquet** for processed datasets and result caches

### Why this stack
- Streamlit is faster for a localhost teaching demo than maintaining separate React and FastAPI apps.
- A single Python codebase reduces coordination overhead for a solo project in VS Code.
- PyTorch is appropriate for the autoencoder and keeps the ML story explicit.
- Lightning is useful only if the training code starts to grow; it is not required for the first working version.
- Plotly integrates well with Streamlit and supports zooming, hovering, and selections.

---

## 4. Data strategy

## 4.1 Dataset reality

Do **not** design around loading the full raw 2023 dataset directly into the frontend.

The app should instead use a **local prepared subset workflow**.

### Required dataset strategy
Implement all of these:

1. A script that downloads or reads one or more monthly files.
2. A preprocessing script that produces a **demo-ready subset**.
3. A cached processed file used by the web app.
4. Configurable sample size.
5. Clear documentation on how to regenerate the subset.

### Strong recommendation
Start with one of these options:

- **Option A (best default):** 1 month only, e.g. January 2023
- **Option B:** 2–3 months combined, then sampled
- **Option C:** full year metadata indexing, but only train on sampled rows

For the lecture demo, the default should be:
- **50,000 to 150,000 sampled rows** after cleaning
- with an additional smaller preset:
  - **10,000 rows** for very fast testing

### Why
The app is for teaching nonlinear dimensionality reduction, not for proving large-scale distributed systems skills. The local demo must remain responsive.

---

## 4.2 Feature design

The app should support a mix of numeric, cyclical, categorical, and engineered features.

### Candidate raw / derived features
The coding agent should implement a feature catalog with metadata.

#### Numeric features
- trip distance
- fare amount
- tip amount
- tolls amount
- total amount
- passenger count
- duration in minutes
- average speed estimate if valid

#### Time-derived features
- pickup hour
- pickup day of week
- pickup month
- weekend flag
- rush-hour flag

#### Location-derived features
- pickup zone ID
- dropoff zone ID
- same-borough flag if lookup available
- airport flag if lookup available

#### Payment / trip metadata
- payment type
- vendor ID
- rate code
- store-and-forward flag if present

### Important preprocessing rules
- Do not feed raw timestamps directly into the model.
- Encode cyclical values properly, e.g. hour -> sin/cos(hour).
- One-hot encode only moderate-cardinality categoricals.
- High-cardinality location IDs should be configurable:
  - either one-hot for small subsets,
  - or embedding-style / frequency-based encoding later.

### Recommended MVP feature groups
The first production-ready version should support at least these groups:

1. **Trip economics**
2. **Trip timing**
3. **Trip geography proxies**
4. **Trip metadata**

The UI should let the student check / uncheck features individually or by group.

---

## 5. ML design

This section should explicitly reflect the lecture framing.

Your notes define nonlinear dimensionality reduction via an autoencoder with:
- encoder `F: R^d -> R^k`,
- decoder `G: R^k -> R^d`,
- `k << d`,
- training objective minimizing reconstruction error, and specifically a **2D bottleneck** for visualization. That is the conceptual center of this app. fileciteturn1file1 fileciteturn1file3

## 5.1 Baselines to implement

The app must support at least:

1. **PCA (2D)**
2. **Autoencoder (2D latent)**

Optional later:
- denoising autoencoder
- UMAP / t-SNE visualization only

Do not implement t-SNE or UMAP before the core app is stable.

## 5.2 Autoencoder architecture

### MVP model
Use a simple fully connected autoencoder.

Example architecture:
- Input dimension = determined after preprocessing
- Encoder: `input -> 128 -> 64 -> 16 -> 2`
- Decoder: `2 -> 16 -> 64 -> 128 -> input`
- Activation: ReLU
- Output layer: linear
- Loss: MSE reconstruction loss

### Configurable hyperparameters from UI
Expose these in the training panel:
- hidden width preset
- number of hidden layers preset
- **nonlinearity**
  - MVP options: `ReLU`, `LeakyReLU`, `GELU`, `Tanh`
  - default: `ReLU`
- **optimizer**
  - default: `Adam`
  - optional: `AdamW`, `SGD`, `RMSprop`, and `Muon` only if a stable local implementation is actually wired in and documented
  - if `Muon` is offered, clearly label it as experimental
- **learning rate**
- batch size
- epochs
- validation split
- random seed
- weight decay
- optional dropout
- optional noise level for denoising mode

### Hyperparameter UX rules
- The training panel must expose `nonlinearity`, `optimizer`, and `learning rate` prominently rather than hiding them in an advanced menu.
- The UI should show safe defaults so the app remains demo-ready with one click.
- The app must validate hyperparameter combinations and fail clearly when a selected optimizer or activation is unsupported.

### Training behavior
- Use train / validation split.
- Track per-epoch train and validation loss.
- Enable early stopping.
- Save best model by validation loss.
- Save scaler / encoder metadata with the model.

This also matches your notes that validation is for model selection and generalization estimation rather than fitting on all observed data. fileciteturn1file4

## 5.3 Preprocessing pipeline

The backend must build a reproducible preprocessing object.

### Required transformations
- missing value handling
- outlier filtering for obviously invalid trips
- train/validation split
- numeric standardization
- categorical encoding
- cyclical encoding for hour / day features
- final feature matrix persistence

### Required artifact outputs
For each training run, save:
- model weights
- preprocessing config
- selected features list
- scaler / encoder objects
- training metrics
- latent coordinates for train data used in the run
- PCA coordinates for comparison

## 5.4 Denoising mode

Only add after the basic app works.

Your notes explicitly discuss denoising autoencoders by corrupting input and reconstructing the original example. This is a strong stretch feature for the lecture demo, but it is not phase-1 critical. fileciteturn1file3

If implemented, support:
- Gaussian noise mode
- masking noise mode
- toggle in UI
- noise strength slider

---

## 6. Visualization design

The visualization is the most important demo surface. Treat it as a first-class feature.

## 6.1 Main plot requirements

The scatter plot must support:
- plotting all visible trips in 2D latent space
- hover tooltip
- click selection
- box/lasso selection
- zoom/pan/reset
- color mapping by chosen attribute
- adjustable point opacity
- adjustable point size

### Tooltip fields
At minimum show:
- trip ID or row index
- pickup datetime
- dropoff datetime
- trip distance
- duration
- fare amount
- tip amount
- total amount
- pickup zone
- dropoff zone
- selected color attribute value

## 6.2 Side panels

### Left control panel
Include:
- dataset preset selection
- feature checklist
- model selection: PCA or Autoencoder
- hyperparameters
- preprocess button
- train button
- load previous run button

### Right inspection panel
Include:
- selected point details
- count of currently selected points
- summary stats of selection
- export selection to CSV option

## 6.3 Comparative view

After MVP, add one of these:
- tab switch between PCA and AE
- side-by-side scatter views
- overlay view with separate color/style

MVP can be a simple radio button for PCA vs autoencoder.

---

## 7. API design

The coding agent should implement a backend API with clean contracts.

### Suggested endpoints

#### `POST /api/data/prepare`
Input:
- dataset preset
- selected features
- cleaning config
- sample size

Output:
- feature schema
- row counts before/after cleaning
- available colorable attributes
- run-ready dataset ID

#### `POST /api/train/autoencoder`
Input:
- dataset ID
- selected features
- hyperparameters
- random seed

Output:
- run ID
- status
- metrics path or summary

#### `GET /api/train/{run_id}/status`
Output:
- queued / running / complete / failed
- current epoch
- latest train loss
- latest validation loss

#### `GET /api/embedding/{run_id}`
Output:
- latent coordinates
- row metadata needed for tooltips/colors

#### `POST /api/pca`
Input:
- dataset ID
- selected features

Output:
- 2D PCA coordinates
- explained variance ratio
- row metadata

#### `GET /api/runs`
Output:
- list of past runs and configs

#### `GET /api/run/{run_id}/details`
Output:
- full configuration
- metrics
- artifact paths

### Important backend rule
Do not return giant unneeded payloads. Return only the columns needed for visualization and inspection.

---

## 8. Repo structure

Use a structure close to the following:

```text
nyc-taxi-autoencoder-demo/
├─ README.md
├─ PLAN.md
├─ .gitignore
├─ .env.example
├─ Makefile
├─ requirements.txt
├─ data/
│  ├─ raw/
│  ├─ processed/
│  └─ artifacts/
├─ scripts/
│  ├─ download_data.py
│  ├─ prepare_subset.py
│  ├─ build_feature_matrix.py
│  └─ smoke_test.py
├─ app/
│  ├─ Home.py
│  ├─ pages/
│  │  ├─ 1_Data_Preparation.py
│  │  ├─ 2_PCA_Baseline.py
│  │  └─ 3_Autoencoder_Explorer.py
│  ├─ components/
│  ├─ ml/
│  ├─ data/
│  ├─ plotting/
│  ├─ services/
│  ├─ state/
│  └─ utils/
├─ tests/
└─ docs/
   ├─ screenshots/
   └─ architecture/
```

---

## 9. Implementation phases

The coding agent should follow these phases in order.
Do not skip ahead unless the earlier phase is already stable.

## Phase 0 — Bootstrap

### Tasks
- Initialize repo.
- Create frontend and backend skeletons.
- Add Python virtual environment setup instructions.
- Add Node setup instructions.
- Add `Makefile` or npm scripts for common workflows.
- Add `.gitignore` for Python, Node, data, artifacts.

### Deliverable
A repo that starts the Streamlit app locally with placeholder pages and a working Python environment.

---

## Phase 1 — Data ingestion and subset preparation

### Tasks
- Implement raw data download/read script.
- Implement subset creation script.
- Implement trip cleaning rules.
- Persist a processed Parquet/CSV subset.
- Produce a small default subset committed only if size is reasonable.

### Cleaning rules
At minimum:
- remove null-critical records
- remove non-positive trip distance
- remove non-positive duration
- remove obviously invalid fares / totals where needed
- optionally cap extreme outliers by quantile filtering

### Deliverable
A reproducible prepared dataset that can be loaded by the backend.

---

## Phase 2 — Feature engineering and preprocessing

### Tasks
- Implement feature catalog.
- Implement feature selection mapping.
- Implement cyclical encoding for temporal features.
- Implement scaling and encoding pipeline.
- Persist transformed matrix and metadata.

### Deliverable
A backend route that returns a prepared dataset ID and schema summary.

---

## Phase 3 — PCA baseline

### Tasks
- Implement PCA pipeline.
- Return 2D coordinates.
- Expose explained variance ratio.
- Add frontend scatter plot for PCA results.
- Add hover tooltips and click panel.

### Deliverable
A working app where the student can select features and view a PCA projection.

This is the first complete end-to-end milestone and should be demoable on its own, since your lecture notes connect PCA directly to linear dimensionality reduction and projection onto a lower-dimensional subspace. fileciteturn1file2

---

## Phase 4 — Autoencoder training

### Tasks
- Implement PyTorch dataset / dataloader.
- Implement configurable AE architecture.
- Implement train/validation loop.
- Add early stopping.
- Save best checkpoint and metrics.
- Expose training status endpoint.

### Deliverable
A successful backend training run producing 2D latent coordinates.

---

## Phase 5 — Interactive AE visualization

### Tasks
- Connect trained latent coordinates to frontend plot.
- Add color-by attribute dropdown.
- Add lasso / box selection.
- Add summary stats panel for selected region.
- Add ability to switch between PCA and AE views.

### Deliverable
The full lecture demo experience.

---

## Phase 6 — Polish and robustness

### Tasks
- Add loading states.
- Add error banners.
- Add input validation.
- Add saved runs list.
- Add example presets.
- Add screenshot assets and GIF for README.
- Add tests.

### Deliverable
A portfolio-ready project.

---

## Phase 7 — Stretch features

Only after Phase 6 is stable.

### Stretch options
- denoising autoencoder
- side-by-side PCA vs AE comparison
- borough / zone map linkage
- nearest-neighbor inspection in latent space
- decoder interpolation demo
- latent density contours / hexbin mode
- clustering overlay in latent space
- sample reconstruction error explorer
- experiment history comparison table

---

## 10. UX details the coding agent must preserve

### Training workflow
The default happy path should be:

1. open app
2. choose dataset preset
3. choose feature group preset
4. click prepare
5. click train
6. see live training progress
7. inspect the 2D latent plot
8. change coloring and inspect clusters

### Presets to include
Implement at least these presets:

#### Feature preset A — “Trip Economics”
- trip distance
- fare amount
- tip amount
- tolls amount
- total amount
- passenger count

#### Feature preset B — “Time + Fare”
- pickup hour sin/cos
- day-of-week sin/cos or one-hot
- trip distance
- duration
- fare amount
- tip amount

#### Feature preset C — “Mixed Demo”
- trip distance
- duration
- fare amount
- tip amount
- payment type
- pickup hour sin/cos
- pickup zone ID encoding
- dropoff zone ID encoding

### Default hyperparameters
Include stable defaults such as:
- epochs: 20
- batch size: 256
- learning rate: 1e-3
- validation split: 0.2
- hidden width: 128
- seed: 42
- nonlinearity: `ReLU`
- optimizer: `Adam`

Optional presets can also be provided:
- **Stable default:** Adam + ReLU
- **Smoother activation preset:** Adam + GELU
- **Experimental preset:** Muon + ReLU, only if fully implemented and tested

These should favor a fast lecture demo over exhaustive optimization.

---

## 11. Performance constraints

The coding agent must design with these practical constraints:

### Frontend
- Do not render millions of SVG points.
- Prefer WebGL-backed scatter plots if available.
- Keep tooltip payloads compact.
- Downsample only if the selected dataset is too large.

### Backend
- Cache processed feature matrices.
- Cache PCA results keyed by dataset config.
- Save AE runs by config hash + timestamp.
- Avoid retraining when the same artifacts already exist unless explicitly requested.

### Demo target
On a normal student laptop, the default workflow should ideally:
- preprocess in under ~10–20 seconds,
- PCA in a few seconds,
- AE training in under ~1–3 minutes for the default subset.

---

## 12. Testing plan

The coding agent must add tests incrementally.

### Backend tests
- preprocessing pipeline returns consistent feature counts
- invalid feature selection fails clearly
- PCA endpoint returns 2D coordinates
- AE training endpoint creates artifacts
- embedding endpoint returns aligned metadata lengths

### App tests
- control panel renders presets
- model toggle switches views
- scatter plot renders returned data
- selected point panel updates on click
- hyperparameter widgets include nonlinearity, optimizer, and learning rate

### Smoke test
Add one script that:
- prepares a tiny subset,
- runs PCA,
- trains a tiny AE for 1–2 epochs,
- confirms output artifacts exist.

---

## 13. Documentation requirements

The repo must contain a strong `README.md`.

### README should include
- project overview
- demo motivation
- why autoencoders for nonlinear dimensionality reduction
- dataset source
- architecture diagram
- setup instructions
- how to run frontend/backend
- how to prepare data
- how to retrain
- screenshots/GIF
- limitations
- future work

### Additional docs
Add a short `docs/architecture.md` explaining:
- data flow
- preprocessing pipeline
- training pipeline
- frontend/backend responsibilities

---

## 14. Resume / GitHub optimization goals

The coding agent should build toward a repo that signals:
- ML understanding
- software engineering structure
- experimentation workflow
- interactive visualization skills
- reproducible local development

### GitHub polish checklist
- clean commits
- no giant raw data committed
- concise repo description
- tagged releases optional
- screenshots in README
- clear folder structure
- example API payloads

### Absolutely do not do
- commit huge raw 2023 data files to GitHub
- mix notebook-only logic with production app logic
- hardcode machine-specific absolute paths
- bury training logic in UI code
- make the lecture demo depend on internet once local artifacts are prepared

---

## 15. Dataset handling and Git policy

The official NYC taxi sources describe these records as individual trip records with fields such as pickup/dropoff times, locations, distances, fares, payment types, and passenger counts, and the TLC publishes monthly trip-record files rather than requiring one monolithic browser-side dataset. citeturn213738search1turn213738search3

Because of that, the repo policy should be:

### Commit to GitHub
- source code
- lightweight config files
- tiny example processed sample if it is small enough
- feature schema examples
- screenshots / docs

### Do not commit
- raw large monthly data files
- large processed matrices
- trained model binaries over reasonable size
- caches and artifact folders unless intentionally small demo assets

### Required `.gitignore` entries
Ignore at least:
- `data/raw/`
- `data/processed/large/`
- `data/artifacts/`
- `.venv/`
- `node_modules/`
- build folders
- `.env`

---

## 16. Nice-to-have lecture features

If time remains after MVP, add one or two of the following high-value lecture features.

### Option 1 — Reconstruction error coloring
Color points by reconstruction error to show where the model struggles.

### Option 2 — Region summary card
When a student selects a cluster, show:
- average fare
- average tip
- average duration
- dominant payment type
- dominant pickup hour band

### Option 3 — PCA vs AE interpretation note
Show a small note explaining:
- PCA = best linear projection baseline
- AE = learned nonlinear compression

This is pedagogically useful because your notes separate linear reduction via PCA/SVD from nonlinear reduction via autoencoders. fileciteturn1file2 fileciteturn1file3

---

## 17. Final acceptance criteria

The project is done when all of the following are true:

1. A fresh user can clone the repo and run it locally from the README.
2. The app launches in browser from localhost.
3. The app loads a prepared taxi subset.
4. The student can choose features from the UI.
5. The student can run PCA and see a 2D plot.
6. The student can train a 2D autoencoder and see a 2D plot.
7. Hover/click shows trip details.
8. The student can zoom and select regions.
9. The student can color by at least 5 attributes.
10. The app stores model artifacts and can reload a previous run.
11. The repo looks polished enough to show on GitHub.

---

## 18. Build order summary for the agent

If the coding agent needs an exact execution order, follow this sequence:

1. scaffold repo and dev environment
2. implement data subset script
3. implement backend dataset loading
4. implement preprocessing pipeline
5. implement PCA flow and Streamlit plot
6. implement feature-selection UI
7. implement AE training module
8. implement training progress UI
9. implement AE latent plot and inspection panel
10. implement selection summaries and coloring
11. add caching and saved-run loading
12. write README and tests
13. polish visuals and demo assets

---

## 19. Explicit instruction to the coding agent

Prioritize **working end-to-end vertical slices** over premature sophistication.

That means:
- get PCA working in the app before advanced autoencoder features,
- get one good dataset subset working before generalized data ingestion,
- get one clean autoencoder training loop working before model experimentation,
- get one reliable interactive plot working before visual polish.

A small, clean, demonstrable project is better than a partially complete ambitious one.
