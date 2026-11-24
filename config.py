"""
config.py - central path configuration for the evaluation scripts.

The project root is the folder containing this file. Override it with the
UAV_ROOT environment variable if the data live elsewhere.
"""

import os

ROOT_DIR = os.environ.get("UAV_ROOT", os.path.dirname(os.path.abspath(__file__)))

SCRIPTS_DIR   = os.path.join(ROOT_DIR, "scripts")
NOTEBOOKS_DIR = os.path.join(ROOT_DIR, "notebooks")
DATASETS_DIR  = os.path.join(ROOT_DIR, "datasets")   # not included: supply the datasets yourself
MANIFESTS_DIR = os.path.join(ROOT_DIR, "manifests")
OUTPUTS_DIR   = os.path.join(ROOT_DIR, "outputs")
FIGURES_DIR   = os.path.join(ROOT_DIR, "figures")

# Trained weights are not included in this repository.
MODELS_DIR = os.path.join(ROOT_DIR, "models")
