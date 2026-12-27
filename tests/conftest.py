"""Shared setup. Run from the project root:   python -m pytest"""
import os

os.environ["LOG_TO_WANDB"] = "0"      # a test must never send a prediction to W&B
