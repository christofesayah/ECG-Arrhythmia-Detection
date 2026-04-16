# ECG Arrhythmia Detection (MIT-BIH)

This repository folder contains the final notebook for binary ECG heartbeat classification:
- Final_Code.ipynb

The project converts MIT-BIH heartbeat labels into:
- 0 = Normal
- 1 = Abnormal (original classes 1, 2, 3, 4)

It uses a recall-focused deep learning pipeline with:
- Stratified train/validation split
- Stratified K-Fold hyperparameter tuning
- CNN + BiLSTM variants (with and without temporal attention)
- Class weighting and focal loss for class imbalance
- Early stopping and learning-rate scheduling

## Dataset

Place dataset files in this folder structure:

Model-Examples/
  data/
    ecg/
      mitbih_train.csv
      mitbih_test.csv

Expected files:
- mitbih_train.csv
- mitbih_test.csv

Dataset source:
https://www.kaggle.com/datasets/shayanfazeli/heartbeat

## Environment

Recommended:
- Python 3.10+
- TensorFlow 2.x
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn

Quick install example:

pip install tensorflow pandas numpy scikit-learn matplotlib seaborn

## How To Run

Open Final_Code.ipynb and run cells in order.

Suggested execution flow:
1. Setup and imports
2. Data load and preprocessing
3. Signal visualization
4. Stratified split
5. Utility functions
6. Model builders
7. K-Fold tuning function
8. Run K-Fold tuning
9. Train final variants
10. Plot confusion matrices
11. Plot training curves

## Outputs

The notebook generates:
- Text classification reports for final models
- Comparison table with recall and F1 emphasis for Abnormal class
- Confusion matrix plots
- Training curves

It also saves:
- comparison_results_final_code.csv
- kfold_tuning_results_final_code.csv

## Notes

- Primary ranking objective is Abnormal class F1, with Abnormal recall as the secondary priority.
- The test set is held out and not used during tuning.
- If training is slow on CPU, reduce max_samples in the K-Fold cell or reduce epochs.
