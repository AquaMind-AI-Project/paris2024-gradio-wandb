import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import sklearn
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.country_model import (
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    build_country_dataset,
)

ALPHAS = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 50.0]


def _make_splits(y):
    bins = pd.cut(y, bins=[-1, 0, 2, 10, 1000], labels=False)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return list(cv.split(np.zeros(len(y)), bins))


def _score_oof(y, oof):
    clipped = np.maximum(0.0, np.asarray(oof, dtype=float))
    mae = float(mean_absolute_error(y, clipped))
    rmse = float(root_mean_squared_error(y, clipped))
    r2 = float(r2_score(y, clipped))
    rho = spearmanr(y, clipped).statistic
    spearman = 0.0 if rho is None or np.isnan(rho) else float(rho)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman": spearman,
    }, clipped


def _build_positive_ridge(alpha):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=float(alpha), positive=True)),
        ]
    )


def _project_url_from_run(run):
    if getattr(run, "project_url", None):
        return run.project_url
    url = getattr(run, "url", None) or ""
    if "/runs/" in url:
        return url.split("/runs/")[0]
    return url or None


def _wandb_init_kwargs(project, entity, name, group, job_type, config=None):
    kwargs = {
        "project": project,
        "name": name,
        "group": group,
        "job_type": job_type,
    }
    if entity:
        kwargs["entity"] = entity
    if config is not None:
        kwargs["config"] = config
    return kwargs


def train_and_evaluate(log_wandb=False):
    df = build_country_dataset()
    X = df[FEATURES]
    y = df["total_medals"].to_numpy(dtype=float)
    splits = _make_splits(y)

    project = os.getenv("WANDB_PROJECT", "paris2024-olympics")
    entity = os.getenv("WANDB_ENTITY") or None
    wandb_mod = None
    wandb_project_url = None
    if log_wandb:
        import wandb as wandb_mod

    tuning_rows = []
    best_alpha = ALPHAS[0]
    best_rmse = float("inf")
    for alpha in ALPHAS:
        pipe = _build_positive_ridge(alpha)
        oof = cross_val_predict(pipe, X, y, cv=splits)
        scores, _ = _score_oof(y, oof)
        tuning_rows.append({"alpha": float(alpha), **scores})
        if scores["rmse"] < best_rmse:
            best_rmse = scores["rmse"]
            best_alpha = float(alpha)

    if wandb_mod is not None:
        run = wandb_mod.init(
            **_wandb_init_kwargs(
                project,
                entity,
                "Country Ridge (positive) - alpha tuning",
                "country-model-tuning",
                "tuning",
                config={"features": FEATURES, "alphas": ALPHAS, "cv_folds": 5},
            )
        )
        for step, row in enumerate(tuning_rows):
            run.log(
                {
                    "alpha": row["alpha"],
                    "cv_mae": row["mae"],
                    "cv_rmse": row["rmse"],
                    "cv_r2": row["r2"],
                    "cv_spearman": row["spearman"],
                },
                step=step,
            )
        run.summary["best_alpha"] = best_alpha
        run.summary["best_cv_rmse"] = best_rmse
        wandb_project_url = _project_url_from_run(run)
        run.finish()

    candidates = {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Ridge (positive, tuned)": _build_positive_ridge(best_alpha),
        "Ridge (unconstrained)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "Poisson GLM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", PoissonRegressor(alpha=1.0, max_iter=1000)),
            ]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=42
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=3,
            random_state=42,
        ),
    }

    cv_results = []
    best_oof = None
    best_metrics = None
    for name, estimator in candidates.items():
        oof = cross_val_predict(estimator, X, y, cv=splits)
        scores, clipped = _score_oof(y, oof)
        cv_results.append({"model": name, **scores})
        if name == "Ridge (positive, tuned)":
            best_oof = clipped
            best_metrics = scores
        if wandb_mod is not None:
            run = wandb_mod.init(
                **_wandb_init_kwargs(
                    project,
                    entity,
                    f"Country - {name}",
                    "country-model-comparison",
                    "cross-validation",
                    config={
                        "model": name,
                        "features": FEATURES,
                        "cv_folds": 5,
                        "alpha": best_alpha if name == "Ridge (positive, tuned)" else None,
                    },
                )
            )
            run.log(
                {
                    "cv_mae": scores["mae"],
                    "cv_rmse": scores["rmse"],
                    "cv_r2": scores["r2"],
                    "cv_spearman": scores["spearman"],
                }
            )
            for k, v in scores.items():
                run.summary[k] = v
            run.finish()

    final_model = _build_positive_ridge(best_alpha)
    final_model.fit(X, y)

    country_oof = []
    for idx, row in df.iterrows():
        pred = float(best_oof[idx])
        actual = int(row["total_medals"])
        country_oof.append(
            {
                "country_code": row["country_code"],
                "country": row["country"],
                "continent": row["continent"],
                "num_athletes": int(row["num_athletes"]),
                "num_sports": int(row["num_sports"]),
                "total_medals": actual,
                "oof_pred": round(pred, 4),
                "residual": round(float(actual - pred), 4),
            }
        )

    payload = {
        "selected_alpha": best_alpha,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "n_delegations": int(len(df)),
        "cv_results": cv_results,
        "tuning_results": tuning_rows,
        "best_metrics": best_metrics,
        "country_oof": country_oof,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if wandb_mod is not None:
        oof_df = pd.DataFrame(country_oof)
        max_val = float(max(oof_df["total_medals"].max(), oof_df["oof_pred"].max())) * 1.05
        fig = px.scatter(
            oof_df,
            x="oof_pred",
            y="total_medals",
            color="continent",
            size="num_athletes",
            hover_name="country",
            hover_data={"num_sports": True, "residual": ":.2f"},
            title="Country Medals: Actual vs Out-of-Fold Expected",
            labels={"oof_pred": "Expected medals (OOF)", "total_medals": "Actual medals"},
        )
        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=max_val,
            y1=max_val,
            line=dict(color="gray", dash="dash"),
        )
        run = wandb_mod.init(
            **_wandb_init_kwargs(
                project,
                entity,
                "Country medal predictor - final model",
                "country-model-final",
                "register",
                config={
                    "model": "Ridge (positive, tuned)",
                    "selected_alpha": best_alpha,
                    "features": FEATURES,
                    "n_delegations": int(len(df)),
                    "sklearn_version": sklearn.__version__,
                },
            )
        )
        run.log(
            {
                "cv_mae": best_metrics["mae"],
                "cv_rmse": best_metrics["rmse"],
                "cv_r2": best_metrics["r2"],
                "cv_spearman": best_metrics["spearman"],
                "country_predictions": wandb_mod.Table(dataframe=oof_df),
                "actual_vs_expected": fig,
            }
        )
        artifact = wandb_mod.Artifact(
            "country-medal-predictor",
            type="model",
            description="Positive Ridge regression predicting total Olympic medals per delegation from pre-Games features",
            metadata={
                "features": FEATURES,
                "selected_alpha": best_alpha,
                "sklearn_version": sklearn.__version__,
                "n_delegations": int(len(df)),
                **best_metrics,
            },
        )
        artifact.add_file(str(MODEL_PATH))
        artifact.add_file(str(METRICS_PATH))
        run.log_artifact(artifact, aliases=["latest", "tuned"])
        wandb_project_url = _project_url_from_run(run)
        run.finish()

    print(f"Delegations: {len(df)}")
    print(f"Selected alpha: {best_alpha}")
    for row in cv_results:
        print(
            f"{row['model']:25s} MAE={row['mae']:.2f}  RMSE={row['rmse']:.2f}  "
            f"R2={row['r2']:.3f}  Spearman={row['spearman']:.3f}"
        )
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    if wandb_project_url:
        print(f"W&B project URL: {wandb_project_url}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-wandb", action="store_true")
    args = parser.parse_args()
    train_and_evaluate(log_wandb=args.log_wandb)


if __name__ == "__main__":
    main()
