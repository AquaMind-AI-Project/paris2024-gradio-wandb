---
title: Paris 2024 Olympics
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
---

# Paris 2024 Olympic Analytics & AI

A Gradio dashboard for the Paris 2024 Olympic Summer Games, with a medal
prediction model tracked and monitored with Weights & Biases.

## Features

- Global filters: country (all 206 delegations), sport and medal type
- Overview: KPIs, medal distribution and top 10 countries
- Global analysis: world map, medal hierarchy and grouped bars
- Athletes: search, profile card with photo, age and gender distributions
- Competition arena: schedule timelines and venue map
- AI prediction: medal probability, explanation, "what if" curve and user feedback
- Country medal predictor: delegation-level medal regression, what-if simulator, over/under-performance analysis

## Run locally

Developed with Python 3.12.

```bash
git clone https://github.com/AquaMind-AI-Project/paris2024-gradio-wandb.git
cd paris2024-gradio-wandb
pip install -r requirements.txt
python app.py
```

To log predictions to W&B, run `wandb login`, then set `LOG_TO_WANDB=1`
before starting the app (PowerShell: `$env:LOG_TO_WANDB="1"`).

## Tests

```bash
pip install pytest
python -m pytest
```

The tests check the key figures, the filters, both models and the data files. GitHub
Actions runs them on every push and every pull request.

## Model

Gradient boosting classifier that estimates an athlete's chance of winning a
medal from age, gender, sport, country and height.

| Test metric | Score |
| ----------- | ----- |
| ROC-AUC     | 0.892 |
| Brier score | 0.082 |

These scores come from a random split, where team-mates of a test athlete can be in
the training part. `python -m src.evaluate` also runs a stricter 5-fold
cross-validation that keeps each team (country + sport + gender) in a single fold:

| 5-fold cross-validation   | ROC-AUC | Brier score |
| ------------------------- | ------- | ----------- |
| Random folds              | 0.884   | 0.083       |
| Whole teams held out      | 0.639   | 0.160       |
| Always the average (18.5%) | 0.500  | 0.151       |

On teams it has never seen, the model still ranks athletes better than chance, but its
probabilities are no better than always answering the average. It mostly recognises
which teams won in Paris. It describes the Paris 2024 Games and is not a forecast of
future Games.

### Country medal model

Positive Ridge regression (`alpha=0.5`) trained on all 206 delegations using only
pre-Games inputs (`num_athletes`, `num_sports`, `num_events`, `num_teams`,
`num_coaches`, `female_share`, `mean_age`, `std_age`), evaluated with stratified
5-fold cross-validation:

| 5-fold cross-validation   | MAE  | RMSE  | R2     | Spearman |
| ------------------------- | ---- | ----- | ------ | -------- |
| Baseline (mean)           | 6.79 | 14.22 | -0.003 | 0.022    |
| **Ridge (positive, tuned)** | **2.21** | **4.93** | **0.879** | **0.709** |
| Ridge (unconstrained)     | 2.32 | 5.31  | 0.860  | 0.715    |
| Poisson GLM               | 3.58 | 10.87 | 0.414  | 0.764    |
| Random Forest             | 2.36 | 6.60  | 0.784  | 0.787    |
| Extra Trees               | 2.25 | 6.15  | 0.812  | 0.803    |
| Gradient Boosting         | 2.51 | 6.76  | 0.773  | 0.776    |

Retrain locally with `python -m src.train_country_model`, or pass `--log-wandb` to
log the tuning curve, model comparisons, predictions table, and versioned artifact
to Weights & Biases.

## Project structure

- `app.py`: main application
- `src/`: tabs, data loading, evaluation, country medal training, model registration and photo table builder
- `notebooks/01_eda_and_training.ipynb`: analysis and training
- `models/`: saved models and country model CV metrics
- `tests/`: automated pytest verification suite
- `data/`: dataset, venue coordinates and photo credits
- `docs/`: demo video and project report

## Athlete photos

The dataset has no pictures. `python -m src.fetch_photos` looks for them on Wikimedia
Commons through Wikidata, and accepts a person only if the birth date is identical and
the name agrees. The app loads each photo from Commons and shows its author and
licence. Athletes without a free photo get their initials.

## Links

- [Demo video](docs/demo_video.mp4)
- [Project report (PDF)](docs/report/report.pdf), with its [LaTeX source](docs/report/report.tex)
- [W&B project (athlete model)](https://forge.coreweave.com/wandb/alaamohammedseghir-higher-school/paris2024-olympics)
- [W&B project (country medal model)](https://forge.coreweave.com/wandb/achiramine004-personal/paris2024-olympics)
- [Dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games)
- [Live app](https://huggingface.co/spaces/alaaeddinem/paris2024-olympics)
