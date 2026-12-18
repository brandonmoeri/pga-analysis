# PGA Course Fit Analysis

[![CI](https://github.com/brandonmoeri/pga-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/brandonmoeri/pga-analysis/actions/workflows/ci.yml)

Does a golfer's game suit a particular course, once you account for how well they are playing right now? This project tests that question on PGA Tour strokes-gained data from 2015 to 2022, and includes a FastAPI + React app built to serve the results.

**The short answer:** recent form does most of the work. Course information adds a small improvement that is only just distinguishable from zero on one season of holdout data.

> **Project status:** the analysis runs end to end on real data, and the app serves the trained models' predictions, rankings and SHAP explanations for every active player at every curated course. A few secondary endpoints still return placeholder values. See [App status](#app-status).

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
- **Course fit metric:** a player's prediction at a course minus their own average across all courses, which separates fit from overall ability.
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

The API reads the tables in `data/processed/` and the models in `models/*.pkl` (a course fit model and three outcome models: made cut, top 10, win). Both are committed, so a fresh clone or a deploy serves predictions without training. `vercel.json` bundles them into the API function.

Rebuild both from the Kaggle CSV with:

```bash
python -m pipeline.train
```

This uses the notebook's features ([pipeline/features.py](pipeline/features.py)) and model settings. It scores each model on the 2022 season, then refits on all seasons, like the notebook's final model, and writes `models/<name>.pkl` with a manifest, `models/<name>.meta.json`. The manifest records the feature list, version, training library versions and the SHA-256 of the `.pkl`. At startup the loader rejects a model whose hash or feature list does not match its manifest. It also rejects one trained with a newer minor version of scikit-learn, XGBoost or NumPy than is installed, before unpickling it, because loading a pickle into an older version of the library that made it is unsupported. Other version differences are logged as warnings. Train under the versions pinned in `requirements.txt` so the models load anywhere those pins are installed. Manifests are generated with the models and committed alongside them. After retraining, commit the new `.pkl` and `.meta.json` files together, along with the tables below.

It then writes the tables the API serves from, to `data/processed/` (`--data-out` to change, `--skip-tables` to skip):

| File | Contents |
|------|----------|
| `players.csv` | One row per player active in the latest season with at least 20 prior events: `player_id`, `player_name` and 10-event form |
| `courses.csv` | The 30 curated courses: `course_id`, `course_name` and characteristics |
| `field_scores.csv` | Every player at every course (about 7,500 rows), scored by all four models, with the feature values behind each score |
| `model_metrics.json` | The 2022 held-out scores below (not written with `--skip-eval`) |

The API answers predictions and rankings by looking rows up in `field_scores.csv`, so no model runs on those requests. Explanations run XGBoost's built-in TreeSHAP on the stored feature row. The tables are reloaded when the files change, so retraining takes effect without restarting the API. Restart it to pick up new models.

| Model | Target | 2022 score | Baseline (training rate) | ROC AUC |
|-------|--------|-----------|--------------------------|---------|
| `course_fit_model` | `sg_total` | RMSE 1.759 | 1.860 | n/a |
| `outcome_made_cut` | made the cut (events with a cut) | Brier 0.221 | 0.243 | 0.67 |
| `outcome_top_10` | finished 10th or better, ties included | Brier 0.080 | 0.084 | 0.71 |
| `outcome_win` | won | Brier 0.0083 | 0.0083 | 0.68 |

The win model ranks players better than chance but its probabilities are no better calibrated than the base rate: 15 of 1,798 test rows are winners. The three outcome models are fit independently, so a player's win probability is not guaranteed to be below their top-10 probability, and win probabilities across a field do not sum to one.

### Tests

```bash
pip install -r requirements.txt
pytest
```

There are 53 tests, and they run on a fresh clone using small fixture tables in `tests/fixtures/` (a slice of the real output, 4 players at 2 courses) and synthetic data:

- `test_endpoints.py` (23): players, courses, predictions, rankings and explanations served from the fixture tables, including two players who share a name, and SHAP contributions that sum to the model's prediction.
- `test_data_service.py` (8): CSV caching and reloading, numeric player IDs, and the 503 response when data is missing.
- `test_model_loader.py` (15): manifest checks including library-version rejection (with `xgboost-cpu` counted as XGBoost), legacy models without manifests, and thread safety of the model cache.
- `test_pipeline.py` (7): no leakage in form and course-history features, trained models load with the notebook's feature list, and the serving tables score every player at every course.

## App status

Behavior with the data and model files present:

| Area | Current behavior |
|------|------------------|
| `GET /api/data/players` | **Works:** `{id, name}` for every player in the field, sorted by surname |
| `GET /api/data/courses` | **Works:** the curated courses |
| `GET /api/health`, `/api/health/models` | **Works:** reports model load state and each model's manifest |
| `POST /api/predictions/player-outcome` | **Works:** fit score, make-cut, top-10 and win probabilities, course history and the top SHAP contributions. Returns 404 for an unknown player or course. The `confidence` field is a fixed value |
| `POST /api/explanations/local` | **Works:** SHAP contributions to the course fit score. Returns 503 if the course fit model isn't loaded |
| `GET /api/explanations/feature-importance` | **Works:** the course fit model's feature importances |
| `POST /api/rankings/tournament` | **Works:** ranks the field at the first course, and across all courses by mean fit score. The body requires `tournament_name` and `courses` |
| `GET /api/rankings/player/{id}/course-fits` | **Works:** the player's fit score and rank at every course |
| `GET /api/rankings/course/{id}/difficulty` | **Placeholder:** fixed values |
| `GET /api/data/stats/player/{id}` | **Works:** the player's 10-event strokes-gained form |
| `GET /api/data/info` | **Partial:** player and course counts come from the processed tables; sources and coverage are fixed values |
| `POST /api/data/update-stats` | **Placeholder:** reports success without fetching data |
| `GET /api/predictions/historical/{id}` | **Not implemented:** returns an empty list |
| WebSocket `/ws/predictions/tournament` | **Works:** streams batched predictions for every player scored at the courses. Requires `tournament_name` and `courses` query parameters |
| CLI (`cli.py`) | `info`, `api`, `update`, `predict` and `rank` run. `explain` and `features` show no results because the CLI never loads the models |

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

- **Results and strokes gained:** [PGA Tour Golf Data 2015-2022](https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022) on Kaggle.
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
- [ ] Add tests that exercise real model output
- [ ] Add weather and betting odds comparisons
- [x] Ship the models and served tables with the deploy (committed, bundled by `vercel.json`)
- [ ] Deploy to Vercel and confirm the function bundle fits the 500 MB Python limit (the API's Linux dependencies measure about 394 MB unzipped)

## License

MIT License

**Author:** Brandon Moeri
