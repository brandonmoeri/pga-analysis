# PGA Course Fit Analysis

[![CI](https://github.com/brandonmoeri/pga-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/brandonmoeri/pga-analysis/actions/workflows/ci.yml)

**Live app:** [pga-analysis.vercel.app](https://pga-analysis.vercel.app)

Does a golfer's game suit a particular course, once you account for how well they are playing right now? This project tests that question on PGA Tour strokes-gained data from 2015 to 2022, and includes a FastAPI + React app built to serve the results.

**The short answer:** recent form does most of the work. Course information adds a small improvement that is only just distinguishable from zero on one season of holdout data.

> **Project status:** the analysis runs end to end on real data, and the app serves the trained models' predictions, rankings and SHAP explanations for every active player at every curated course. Every endpoint serves real data. See [App status](#app-status).

## Findings

The analysis lives in [notebooks/course_fit_analysis.py](notebooks/course_fit_analysis.py). It predicts `sg_total`, a player's strokes gained per round relative to the field, for 25 courses with curated data. Models train on 2015-2021 (13,196 player-events) and are scored on the 2022 season (1,798 player-events across 15 events).

| Model | RMSE | MAE | R² | Within-event rank corr. |
|-------|------|-----|----|-------------------------|
| Baseline (training mean) | 1.860 | 1.450 | 0.000 | n/a |
| XGBoost: form only | 1.774 | 1.385 | 0.089 | 0.308 |
| XGBoost: form + course history | 1.769 | 1.381 | 0.095 | 0.320 |
| XGBoost: all features | 1.759 | 1.378 | 0.105 | 0.334 |
| LightGBM: all features | 1.760 | 1.378 | 0.104 | 0.333 |

- **Form is the main signal.** It improves RMSE by 0.085 over the baseline and accounts for 62% of the SHAP attribution. `sg_total_last_10` is the strongest single feature.
- **The course effect is small.** Adding course features improves RMSE by another 0.015. The 95% event-level bootstrap interval is 0.001 to 0.029, so the gain is above zero, but only just.
- **Low R² is expected.** A single tournament is mostly noise, so the within-event rank correlation is the more useful measure: about 0.33 between predicted and actual results.

The course results are also limited by the data: 25 courses, 15 test events, and hand-curated course attributes. The notebook ends by ranking the current field at each course and listing each player's best and worst course fits.

Figures are from the library versions pinned in `requirements.txt` and `requirements-dev.txt`. Other versions may shift the last decimal place.

## Method

- **No label leakage:** rolling features apply `shift(1)` before the window, so an event never contributes to its own features.
- **Time-based validation:** the test set is a full later season, not a random sample of rows.
- **Uncertainty:** the course-feature gain is bootstrapped by resampling whole test events (2,000 resamples), since players in the same event share conditions.
- **Features:** 10-event rolling strokes gained by category, 5-event form and momentum, prior results at the course, course attributes (length, fairway width, green size, rough, hazards, elevation, slope), and skill × course interactions.
- **Course fit metric:** a player's prediction at a course minus their own average across all courses, which separates fit from overall ability. The app shows both numbers: `predicted_sg` (will they play well here?) and `course_fit` (does this course suit them more than their usual level?). The notebook averages over its 25 modelled courses, while the app averages over all 30 served courses.
- **Interpretation:** SHAP values for global importance, grouped by feature family.

## Running the analysis

Requires Python 3.11+.

1. Download the [PGA Tour Golf Data 2015-2022](https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022) dataset from Kaggle.
2. Save `ASA All PGA Raw Data - Tourn Level.csv` in `data/raw/kaggle/`.
3. Install dependencies and run the notebook:

```bash
pip install -r requirements-dev.txt
python notebooks/course_fit_analysis.py
```

In VS Code you can also run it cell by cell using the `# %%` markers.

The notebook's data loading and feature engineering live in [pipeline/features.py](pipeline/features.py), shared with the training script below, so the models the API loads use the same features as the results above.

## Running the app

```bash
# Backend: http://localhost:8000 (interactive docs at /docs)
pip install -r requirements.txt
uvicorn backend.app.main:app --reload

# Frontend, in a second terminal
cd frontend
npm install
npm run dev
```

`requirements.txt` holds only what the API, tests and `pipeline.train` need. `requirements-dev.txt` adds the notebook's libraries (LightGBM, SHAP, plotting, Jupyter). On Linux both install `xgboost-cpu`, the CPU-only build of XGBoost, because the regular Linux wheel pulls in CUDA libraries several hundred MB in size.

`docker compose up` is also configured, serving the frontend on port 3000 and the API on port 8000. The backend container mounts `data/` and `models/`.

Players are identified by the Kaggle dataset's player key (`9478` is S. Scheffler), because names aren't unique: the dataset has two `C. Thompson`s and two `T. Lee`s. Courses use the `course_id` from `course_characteristics.csv`, such as `Augusta National`. `GET /api/data/players` returns `{id, name}` pairs, and the Predictions, Rankings and Explanations pages pick players and courses from searchable dropdowns by name.

### Data and model files

The API reads the tables in `data/processed/` and the course fit model in `models/course_fit_model.pkl`. Both are committed, so a fresh clone or a deploy serves predictions without training. `vercel.json` bundles them into the API function.

Rebuild both from the Kaggle CSV with:

```bash
python -m pipeline.train
```

This uses the notebook's features ([pipeline/features.py](pipeline/features.py)) and model settings. It scores the model on the 2022 season, then refits on all seasons, like the notebook's final model, and writes `models/course_fit_model.pkl` with a manifest, `models/course_fit_model.meta.json`. It also writes `models/outcome_simulation.json`, the simulation settings described below. The manifest records the feature list, version, training library versions and the SHA-256 of the `.pkl`. At startup the loader rejects a model whose hash or feature list does not match its manifest. It also rejects one trained with a newer minor version of scikit-learn, XGBoost or NumPy than is installed, before unpickling it, because loading a pickle into an older version of the library that made it is unsupported. Other version differences are logged as warnings. Train under the versions pinned in `requirements.txt` so the models load anywhere those pins are installed. Manifests are generated with the models and committed alongside them. After retraining, commit the new `.pkl`, `.meta.json` and `outcome_simulation.json` together, along with the tables below.

It then writes the tables the API serves from, to `data/processed/` (`--data-out` to change, `--skip-tables` to skip):

| File | Contents |
|------|----------|
| `players.csv` | One row per player active in the latest season with at least 20 prior events: `player_id`, `player_name` and 10-event form |
| `courses.csv` | The 30 curated courses: `course_id`, `course_name` and characteristics |
| `field_scores.csv` | Every player at every course (about 7,500 rows): `predicted_sg` (the model's strokes gained), `course_fit` (`predicted_sg` minus the player's mean across all courses), each one's rank in the course's field, simulated made-cut, top-10 and win probabilities, `in_field`, and the feature values behind the prediction |
| `model_metrics.json` | The 2022 held-out scores below (not written with `--skip-eval`) |

**Data credit:** `players.csv` and `field_scores.csv` are derived from [PGA Tour Golf Data 2015-2022](https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022) by Rob Mulla on Kaggle, released under [CC0 1.0 (public domain)](https://creativecommons.org/publicdomain/zero/1.0/). The dataset's description says the data was pulled from [Advanced Sports Analytics](https://www.advancedsportsanalytics.com/pga-raw-data). `courses.csv` comes from the curated `data/raw/courses/course_characteristics.csv`.

The API answers predictions and rankings by looking rows up in `field_scores.csv`, so no model runs on those requests. Explanations run XGBoost's built-in TreeSHAP on the stored feature row. The tables are reloaded when the files change, so retraining takes effect without restarting the API. Restart it to pick up new models.

#### Outcome probabilities

Made-cut, top-10 and win probabilities come from simulating each event 10,000 times ([pipeline/simulate.py](pipeline/simulate.py)), not from a model per outcome. Each player's strokes gained in a round is the course fit model's prediction (`predicted_sg`) plus two kinds of noise: one draw for the player's whole event (τ = 0.8) and one for each round (σ = 3.0). Rounds 1 and 2 decide the cut, rounds 3 and 4 the finish, and totals are rounded to whole strokes so players tie as they do in real events. τ and σ are chosen from a small grid by log loss on 2015-2021 events, using predictions from models that did not see each event's season.

Because every probability comes from the same simulated finishes, they are consistent. Across a field, win probabilities sum to 1, made cuts to the cut size, and top 10s to about 11, because ties for 10th all count, as they do in the training target. For every player, P(win) ≤ P(top 10) ≤ P(made cut).

Each course's field takes its size and cut from that course's latest event in the data. For example, Augusta National has 78 players and 49 made the cut, and East Lake has 30 players and no cut. Courses with no event in the data use 156 players and a cut of 65. The field is the active players with past starts at the course, then the rest by current form, up to that size. Players outside it (`in_field` is false) get probabilities as if they had replaced the field's weakest entrant. Probabilities sum to 1 over the players in the field only. Rankings list players from inside and outside it together, and each outsider's probability assumes they took someone's place, so summing a ranking's win probabilities can give more than 1. A ranking of a subset of the field can sum to less.

| Model | Target | 2022 score | Baseline (training rate) | ROC AUC |
|-------|--------|-----------|--------------------------|---------|
| `course_fit_model` | `sg_total` | RMSE 1.759 | 1.860 | n/a |
| Simulation | made the cut (events with a cut) | Brier 0.219 | 0.243 | 0.69 |
| Simulation | finished 10th or better, ties included | Brier 0.080 | 0.084 | 0.72 |
| Simulation | won | Brier 0.0082 | 0.0083 | 0.76 |

The 2022 events are simulated with their real fields and cuts, using a course fit model and noise fitted only on earlier seasons. Entrants with too little history for the model are simulated at the average strokes gained of such players. For comparison, XGBoost classifiers trained on each outcome separately score Brier 0.221, 0.080 and 0.0083 (ROC AUC 0.67, 0.71 and 0.68). The simulation is as good or better on all three, and its win probabilities beat the base rate, which the win classifier's did not. Only 15 of 1,798 test rows are winners, so the win scores are noisy. `model_metrics.json` records both sets of scores.

### Tests

```bash
pip install -r requirements.txt
pytest
```

There are 80 tests, and they run on a fresh clone. Most use small fixture tables in `tests/fixtures/` (a slice of the real output, 4 players at 2 courses) and synthetic data. `test_served_model.py` reads the committed model and tables instead:

- `test_endpoints.py` (33): players, courses, predictions, rankings, course fit spread, data info and explanations served from the fixture tables, including rankings by predicted SG or by course fit, two players who share a name, whether a player is in the simulated field, and SHAP contributions that sum to the model's prediction.
- `test_data_service.py` (9): CSV caching and reloading, numeric player IDs, and the 503 response when data is missing.
- `test_cli.py` (4): the CLI's `explain` and `features` commands load the model and print results, and exit with a message when it's missing.
- `test_model_loader.py` (15): manifest checks including library-version rejection (with `xgboost-cpu` counted as XGBoost), legacy models without manifests, and thread safety of the model cache.
- `test_pipeline.py` (10): no leakage in form and course-history features, the trained model loads with the notebook's feature list, historical events are simulated with their full fields, the simulation's noise is chosen from its grid, and the serving tables score every player at every course, with course fit centred on each player's mean and probabilities that add up over each field.
- `test_served_model.py` (4): the committed `course_fit_model.pkl`, loaded with the API's manifest checks, reproduces every `predicted_sg` in the committed `field_scores.csv` from that table's stored features, each `course_fit` is `predicted_sg` minus the player's mean, and every player is scored once at every course. These fail if the model or the tables are retrained or edited without the other.
- `test_simulate.py` (6): the simulation's probabilities add up across a field and are ordered (win ≤ top 10 ≤ made cut), no-cut events, determinism, and probabilities for players outside the field.

## App status

Behavior with the data and model files present:

| Area | Current behavior |
|------|------------------|
| `GET /api/data/players` | **Works:** `{id, name}` for every player in the field, sorted by surname |
| `GET /api/data/courses` | **Works:** the curated courses |
| `GET /api/health`, `/api/health/models` | **Works:** reports model load state and each model's manifest |
| `POST /api/predictions/player-outcome` | **Works:** predicted SG, course fit, make-cut, top-10 and win probabilities, course history and the top SHAP contributions. Returns 404 for an unknown player or course |
| `POST /api/explanations/local` | **Works:** SHAP contributions to the predicted SG. Returns 503 if the course fit model isn't loaded |
| `GET /api/explanations/feature-importance` | **Works:** the course fit model's feature importances |
| `POST /api/rankings/tournament` | **Works:** ranks the field at the first course, and across all courses by its mean, using `predicted_sg` (the default) or `course_fit` as `sort_by` says. Each row carries both. The body requires `tournament_name` and `courses` |
| `GET /api/rankings/player/{id}/course-fits` | **Works:** the player's predicted SG and course fit at every course, best fit first, with their rank in each field by both |
| `GET /api/rankings/course/{id}/difficulty` | **Works:** the mean and spread of course fit and predicted SG across the course's field, and its rank among courses by fit spread (`selectivity_rank`, 1 = separates players most) |
| `GET /api/data/stats/player/{id}` | **Works:** the player's 10-event strokes-gained form |
| `GET /api/data/info` | **Works:** player and course counts, and when the field scores were last written |
| WebSocket `/ws/predictions/tournament` | **Works locally and in Docker only:** streams batched predictions for every player scored at the courses. Requires `tournament_name` and `courses` query parameters. Not available on the Vercel deploy, because Vercel functions can't host WebSockets |
| CLI (`cli.py`) | **Works:** `predict`, `rank`, `explain`, `features`, `info` and `api`. `explain` and `features` load the course fit model themselves |

The React app has Dashboard, Predictions, Rankings and Explanations pages, and it inherits the behavior above.

## Project structure

```
pga-analysis/
├── notebooks/
│   └── course_fit_analysis.py   # The analysis: models, SHAP, rankings
├── pipeline/
│   ├── features.py              # Data loading and features, shared by notebook and training
│   └── train.py                 # Trains the models and writes the tables the API serves
├── backend/app/
│   ├── main.py                  # FastAPI entry point
│   ├── routers/                 # API routes
│   ├── services/                # Prediction, ranking and data services
│   ├── websockets/              # Prediction stream
│   └── utils/model_loader.py    # Model cache and manifest checks
├── frontend/src/                # React + TypeScript dashboard
├── models/                      # Output of pipeline.train: models and manifests (committed)
├── data/processed/              # Output of pipeline.train: players, courses, field scores (served tables committed)
├── data/raw/courses/            # Curated course characteristics
├── tests/                       # API, data service, model loader and pipeline tests
├── cli.py                       # Command-line interface
└── docker-compose.yml           # Backend and frontend containers
```

## Data sources

- **Results and strokes gained:** [PGA Tour Golf Data 2015-2022](https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022) by Rob Mulla on Kaggle, licensed [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), which allows redistribution. Its description credits [Advanced Sports Analytics](https://www.advancedsportsanalytics.com/pga-raw-data) as the original source.
- **Course characteristics:** a curated file of 30 courses, committed at `data/raw/courses/course_characteristics.csv`. The notebook uses the 25 that match tournament data.

## Tech stack

- **Analysis:** pandas, scikit-learn, XGBoost, LightGBM, SHAP
- **Backend:** FastAPI, Pydantic, WebSockets, joblib
- **Frontend:** React, TypeScript, Vite, Tailwind CSS

## Roadmap

- [x] Serve the notebook's model through the API in place of the placeholder services
- [x] Train the API's models from the notebook's features (`python -m pipeline.train`)
- [x] Build the processed data files from the same pipeline (`python -m pipeline.train`)
- [ ] Extend course coverage and test the course effect on more seasons
- [x] Add tests that exercise real model output
- [ ] Add weather and betting odds comparisons
- [x] Ship the models and served tables with the deploy (committed, bundled by `vercel.json`)
- [x] Deploy to Vercel and confirm the function bundle fits the 500 MB Python limit (the API's Linux dependencies measure about 394 MB unzipped)

## License

MIT License

**Author:** Brandon Moeri
