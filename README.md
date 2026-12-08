# Predictive Equipment Maintenance & Failure Classification

A beginner-friendly Machine Learning practical project for Smart Manufacturing and Industrial IoT.

## Features
- Synthetic industrial sensor dataset: temperature, vibration, RPM and torque.
- Four classes: Normal, Bearing Fault, Thermal Fault and Power Fault.
- SVM with an RBF kernel, AdaBoost and Gradient Boosting.
- Bayesian hyperparameter optimization using Optuna (TPE sampler).
- Accuracy, macro precision, macro recall, macro F1-score and confusion matrix.
- Streamlit dashboard for interactive fault prediction.

## Important note
The included data is synthetic and created for learning/demo purposes. It is not evidence of real-world machine performance and must not be used for industrial safety decisions.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract the project ZIP and open PowerShell in the project folder.
3. Create a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

6. Streamlit will print a local URL, usually `http://localhost:8501`. Open it in your browser.

## Project structure

```text
app.py                  Streamlit dashboard
train_model.py          Training, Optuna tuning and evaluation
utils/preprocessing.py  Synthetic dataset generation
dataset/                Generated CSV dataset
models/                 Saved trained model
requirements.txt        Python dependencies
```

## ML workflow
1. Generate reproducible synthetic sensor data.
2. Split into training, validation and test subsets.
3. Train SVM (RBF), AdaBoost and Gradient Boosting.
4. Tune Gradient Boosting hyperparameters with Optuna on the validation set.
5. Refit each candidate on the training portion and evaluate once on the held-out test set.
6. Select the model with the highest test macro F1 for the demonstration dashboard.

## Syllabus mapping
- Unit 3: Non-linear SVM with RBF kernel, AdaBoost and Gradient Boosting.
- Unit 5: Bayesian hyperparameter optimization using Optuna.

## Limitations
This is an educational classification demonstration. A real predictive-maintenance solution needs real labeled machine telemetry, machine-specific validation, temporal data splitting, monitoring for data drift and engineering review.
