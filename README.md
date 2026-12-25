---
title: Paris 2024 Olympics
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
---

---
title: Paris 2024 Olympics
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
---

# Paris 2024 Olympic Analytics & AI

A Gradio dashboard for the Paris 2024 Olympic Summer Games, with a medal
prediction model tracked and monitored with Weights & Biases.

## Features

- Global filters: country, sport and medal type
- Overview: KPIs, medal distribution and top 10 countries
- Global analysis: world map, medal hierarchy and grouped bars
- Athletes: search, profile card, age and gender distributions
- Competition arena: schedule timelines and venue map
- AI prediction: medal probability, explanation and user feedback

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

## Model

Gradient boosting classifier that estimates an athlete's chance of winning a
medal from age, gender, sport, country and height.

| Test metric | Score |
| ----------- | ----- |
| ROC-AUC     | 0.892 |
| Brier score | 0.082 |

It describes the Paris 2024 Games and is not a forecast of future Games.

## Project structure

- `app.py`: main application
- `src/`: tabs, data loading, evaluation and model registration
- `notebooks/01_eda_and_training.ipynb`: analysis and training
- `models/`: saved model
- `data/`: dataset and venue coordinates

## Links

- [W&B project](https://forge.coreweave.com/wandb/alaamohammedseghir-higher-school/paris2024-olympics)
- [Dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games)
- [Live app](https://huggingface.co/spaces/alaaeddinem/paris2024-olympics)
