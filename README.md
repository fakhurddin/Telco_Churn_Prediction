# Customer Churn Predictor

Spot telecom customers who are likely to cancel, see **why**, and get a suggested next step.

**[Live demo](https://fakhurddin-churn-predictor.streamlit.app/)** · Python · scikit-learn · Streamlit

![App screenshot](docs/app-screenshot.png)

> The free demo host puts the app to sleep after a period of no visits. If you see a
> "wake up" screen, click the button and wait a few seconds.

## The problem

Keeping a customer is cheaper than winning a new one. A retention team needs to know
**who** is likely to leave, **why**, and **what to offer**, early enough to act.

## Results

Measured once on **1,407 customers the model never saw** while it was being built:

| Metric | Value | What it means |
|---|---|---|
| Recall | **81%** | Catches about 8 in 10 customers who leave |
| Precision | **50%** | Half of flagged customers really leave (the base rate is 27%) |
| ROC-AUC | **0.84** | Ranks leavers above stayers well (1.0 = perfect) |
| PR-AUC | 0.66 | Precision-recall quality (a random model scores 0.27) |
| Accuracy | 73% | Not the goal: flagging nobody would also be ~73% accurate |
| Brier score | 0.137 | Probabilities match reality (see the calibration chart) |

The flag threshold is **27%**, chosen so the model catches about 80% of leavers. The cost is
false alarms, which is a good trade when a retention offer costs much less than a lost customer.

| Confusion matrix (test set) | Calibration (test set) |
|---|---|
| ![Confusion matrix](data/model_plots/02_confusion_matrix.png) | ![Calibration](data/model_plots/04_calibration.png) |

## What the app does

- **Check a customer:** enter details and see the churn chance on a Low / Medium / High scale,
  the details that push it up or down, and suggested retention actions. Results update
  instantly, and three example customers are one click away.
- **Score a list:** upload a CSV (up to 5,000 rows), get every customer's churn chance, risk
  level and main reason, sorted by risk, filter by risk level and download the result. A
  built-in guide lists every column and its allowed values.
- **Model quality:** honest test-set numbers in plain words, charts, how it was built, a short
  glossary and the limits.

## How it was built

1. **Data:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),
   7,043 customers. 11 brand-new customers with no billing history were removed, leaving 7,032.
2. **Features:** tenure, contract, internet and phone services, add-ons, billing and household
   details. Monthly and total charges were **left out on purpose**: the bill is set by the services
   chosen, and total charges are roughly tenure x monthly charges. Keeping them added no accuracy
   (CV ROC-AUC 0.846 vs 0.845) but made explanations contradict each other.
3. **No leakage:** a stratified 20% test set is held out first. Every model is one scikit-learn
   pipeline (scaling + one-hot encoding + model), so preprocessing is re-fitted inside each fold.
4. **Fair comparison:** models tuned with 5-fold cross-validation on the training set only:

   | Model | CV ROC-AUC |
   |---|---|
   | Logistic Regression | 0.845 |
   | Random Forest | 0.847 |
   | **Gradient Boosting** (chosen) | **0.850** |

5. **Realistic probabilities:** no synthetic oversampling, so the model learns the real 27% churn
   rate. Calibration was tested and only kept if it clearly helped (it did not).
6. **Threshold:** picked from out-of-fold predictions to reach 80% recall, then the final model was
   evaluated once on the test set.
7. **Explanations:** for each input, the app swaps the customer's value for those of typical
   customers and measures how much the churn chance moves. Positive = raises risk.

## Run it yourself

```bash
git clone https://github.com/fakhurddin/Telco_Churn_Prediction.git
cd Telco_Churn_Prediction
pip install -r requirements.txt      # Python 3.11 or newer (the demo runs on 3.13)
streamlit run app.py
```

To rebuild everything from the raw data (cleaning, charts, training):

```bash
pip install -r requirements-dev.txt
python run_pipeline.py          # add --no-eda to skip charts, --app to launch the app after
pytest                          # run the tests
```

## Project structure

```
app.py                  Streamlit app
run_pipeline.py         Runs the full pipeline on any OS
src/
  config.py             Paths, model inputs and colours shared by every step
  data_cleaning.py      Drop customers with no bill yet, encode the target
  eda.py                Exploratory charts -> data/eda_plots/
  train_model.py        Compare, tune, pick threshold, evaluate, save
  predict.py            Load the model, score and explain customers
tests/
  test_predict.py       Checks scoring, risk levels, explanations and input errors
models/
  churn_model.joblib    Trained pipeline + threshold + metrics
  metrics.json          The numbers above, machine-readable
data/
  telco_churn.csv       Raw data
  telco_churn_clean.csv Cleaned data
  eda_plots/            Exploratory charts
  model_plots/          Evaluation charts
```

## Limitations

- A public sample from one telecom company at one point in time. Before real use, retrain on the
  company's own recent data and check the results again.
- About half of flagged customers would have stayed anyway. Use the threshold that fits the real
  cost of an offer versus a lost customer.
- Explanations show what the model relies on, not proven causes.

## License

[MIT](LICENSE)
