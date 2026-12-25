import wandb

run = wandb.init(project="paris2024-olympics", name="Register model",
                 job_type="register")

model = run.use_artifact("medal-predictor:latest", type="model")
run.link_artifact(model, target_path="wandb-registry-model/medal-predictor",
                  aliases=["production"])
run.finish()