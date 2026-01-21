## Project Overview

This project involves the analysis of **Infinity Paste Production Data (Vegemite Manufacturing)**, specifically focusing on the `good.csv` dataset. The goal is to apply Machine Learning techniques to predict product quality (Solids Consistency) based on various sensor readings (pressure, flow, temperature).

This assessment demonstrates the end-to-end process of a machine learning workflow:
1.  **Exploratory Data Analysis (EDA)**
2.  **Data Cleaning & Preprocessing**
3.  **Feature Engineering (Normalization & Composite Features)**
4.  **Feature Selection**
5.  **Model Training (Decision Tree Classifiers)**
6.  **Performance Evaluation**

## Dataset

The dataset represents sensor readings from the **TFE (Triple Effect Evaporator)** and **FFTE (Forced Circulation Finishing Effect)** systems.

*   **Target Variable**: `TFE Production solids PV` (Process Value) - Discretized into 5 classes (Very Low to Very High).
*   **Features**: Includes various sensor metrics such as Feed Solids, Steam Pressure, Input Flow, etc.

## Repository Structure

*   `analysis.py`: The main Python script that performs the entire analysis pipeline.
*   `Portfolio_Assessment_1.pdf`: Detailed report and requirements for the assessment.
*   **Generated Outputs**:
    *   `accuracy_table.txt`: A summary of the accuracy scores for the 5 tested models.
    *   `class_distribution.png`: Bar chart showing the balance of the target classes.
    *   `correlation.png`: Heatmap showing feature correlations.
    *   `*.csv`: Various processed datasets created during the pipeline (`converted_production.csv`, `normalised_production.csv`, etc.).

## Requirements

To run the analysis code, you need the following Python libraries:

*   pandas
*   numpy
*   matplotlib
*   seaborn
*   scikit-learn

You can install them using pip:

```bash
pip install -r requirements.txt
```
*(Note: Ensure `requirements.txt` contains these dependencies)*

## How to Run

1.  Ensure the raw data file is available at the expected location (or update `INPUT_FILE` in `analysis.py`).
2.  Run the main script:
    ```bash
    python analysis.py
    ```
3.  The script will:
    *   Load and clean the data.
    *   Generate class labels.
    *   Perform feature engineering and selection.
    *   Train 5 different Decision Tree models.
    *   Print the accuracy of each model to the console.
    *   Save processed CSVs and Plot images to the current directory.

## Model Summary

Five models were developed and compared to understand the impact of data processing steps:

1.  **Model 1 (Raw Features)**: Basement model with original data.
2.  **Model 2 (Normalized Features)**: Features scaled to [0, 1]. **(Best Performer)**
3.  **Model 3 (Normalized + Composite)**: Added engineered features.
4.  **Model 4 (Selected Composite)**: Only using engineered features.
5.  **Model 5 (Selected Raw)**: Subset of raw features.

## Results
Detailed results and observations are discussed in `Portfolio_Assessment_1.pdf`.
