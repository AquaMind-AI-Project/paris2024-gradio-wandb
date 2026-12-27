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

The tests check the key figures, the filters, the prediction and the data files. GitHub
Actions runs them on every pull request and on every push to `main`.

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

## Project structure

- `app.py`: main application
- `src/`: tabs, data loading, evaluation, model registration and photo table builder
- `notebooks/01_eda_and_training.ipynb`: analysis and training
- `models/`: saved model
- `data/`: dataset, venue coordinates and photo credits
- `docs/`: demo video and project report
- `tests/`: automated tests

## Athlete photos

The dataset has no pictures. `python -m src.fetch_photos` looks for them on Wikimedia
Commons through Wikidata, and accepts a person only if the birth date is identical and
the name agrees. The app loads each photo from Commons and shows its author and
licence. Athletes without a free photo get their initials.

## Links

- [Demo video](docs/demo_video.mp4)
- [Project report (PDF)](docs/report/report.pdf), with its [LaTeX source](docs/report/report.tex)
- [W&B project](https://forge.coreweave.com/wandb/alaamohammedseghir-higher-school/paris2024-olympics)
- [Dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games)
- [Live app](https://huggingface.co/spaces/alaaeddinem/paris2024-olympics)
