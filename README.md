# Stat3654FinalProject

POPULAR VIDEO GAMES DASHBOARD - CS/STAT 3654 Term Project (Fall 2026)
Front end: Taylor Ferguson      Back end: Thandie Anim-Offei
Live dashboard: https://vg-dashboard-785199439556.us-central1.run.app/
Dataset: https://www.kaggle.com/datasets/matheusfonsecachaves/popular-video-games

FILES
  Dockerfile, requirements.txt, .dockerignore   Deployment (repo root).
  data/data.py              Loads data/backloggd_games.csv, parses it, and runs
                            backend_api.clean() on it.
  backend/backend_api.py    All analytics (cleaning, stats, tests, regression,
                            PCA, classification, clustering).
  frontend/app.py           Dash entry point (navbar, global filters, tabs, CSV
                            download). Exposes `server` for gunicorn.
  frontend/components.py    Plot theme, cards, controls, badges, tables, filters.
  frontend/tabs/*.py        One file per main tab (layouts + callbacks).
  frontend/static_figures.py  Static report figures (matplotlib/seaborn) and
                            PrettyTable summary tables. Run from the repo root:
                            python frontend/static_figures.py
                            Writes every PNG and tables.txt to figures/.
  frontend/assets/          style.css and videogamelogo.png (served by Dash).

RUN LOCALLY
  1. The Kaggle CSV goes in data/.
  2. Settings > Project > Python Interpreter > add a Python 3.11 virtualenv
     at the repo root (.venv), then: pip install -r requirements.txt
  3. Right-click frontend/app.py > Run, and open http://127.0.0.1:8080

RUN IN DOCKER (same container as production; from the repo root)
  docker build -t vg-dashboard .
  docker run --rm -p 8080:8080 vg-dashboard
  open http://127.0.0.1:8080

TABS
  Numerical, Categorical, Time series (ACF)                        (exploration)
  Data Prep & Bias, Statistics & Tests, Regression, PCA & Outliers,
  Classification, Clustering                                       (back-end results)
  The filter bar (release-year RangeSlider, genres, platform) slices the data
  for every tab.
