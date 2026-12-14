# Swiggy Care Copilot

## Overview
A six-part AI/ML capstone that uses synthetic food-delivery data to predict refund risk, classify customer-care tickets, retrieve policy information, and serve a tool-using care assistant. This repository is being developed incrementally; Part A is implemented first.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to reproduce
Run these commands from the repository root, in order:
```bash
python src/generate_data.py
python src/run_part_a.py
```

## Repository layout
- `src/`: reusable Python modules and scripts.
- `data/raw/`: untouched generator outputs.
- `data/processed/`: cleaned and engineered data.
- `docs/`: Markdown audit and EDA reports.
- `models/`: serialized model artefacts added in Part B onward.
- `prompts/`: prompt templates added in Part D.

## Versions used
Record the versions from your own environment using `python --version` and `pip show numpy pandas scikit-learn`. Environment used to execute Part A: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and tabulate 0.10.0. These are pinned in `requirements.txt`; record your own versions if they differ.
