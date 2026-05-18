```markdown
# MarketingExampleLocalBot

A binary classification project predicting the `ordered` target variable using customer marketing data.

## Project structure

```
Customer_Propensity_to_Buy_slides.html
business_deck.html
main.py
requirements.txt
streamlit_app.py
artifacts/
  experiments.json
  models/
    model.pkl
  preprocessors/
    preprocessors.pkl
  reports/
    lift.json
    results.txt
data/
  training_sample.csv
src/
  __init__.py
  data/
    __init__.py
    loader.py
  features/
    __init__.py
    engineer.py
  model/
    __init__.py
    evaluate.py
    train.py
  utils/
    __init__.py
    config.py
    experiment_tracker.py
```

## How to reproduce locally

```bash
pip install -r requirements.txt
python main.py
```

## Results

| # | Timestamp           | Model                  | Accuracy |
|---|---------------------|------------------------|----------|
| 1 | 2026-05-18 18:34:03 | RandomForestClassifier | 0.9581   |

## CI/CD

GitHub Actions trains the model on every push and publishes model artifacts.

## Dataset

The dataset CSV is included for full reproducibility.

## Presentation

Open `Customer_Propensity_to_Buy_slides.html` in a browser for an interactive slide deck.
```