
# Breast Cancer Diagnostic Analysis (Week 2 Portfolio - NVHQ)

This project analyzes the **Breast Cancer Wisconsin (Diagnostic)** dataset to predict tumor malignancy using Decision Tree classifiers. This version follows a **procedural programming** approach.

## 📂 Project Structure

- **`analysis.py`**: The main Python script that performs data loading, cleaning, feature engineering, model training, and evaluation.
- **`analysis.ipynb`**: A Jupyter Notebook version of the analysis for interactive exploration.
- **`Portfolio_Assessment_1.md`**: The detailed report explaining the methodology and results.
- **`data-detail.txt`**: Detailed information about the dataset.
- **`*.csv`**: Generated datasets (raw, normalized, feature engineered, etc.).
- **`*.png`**: Generated plots for class distribution and correlation.

## 🚀 How to Run

1.  **Install Dependencies**:
    Make sure you have Python installed. Install the required libraries using:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Analysis Script**:
    ```bash
    python analysis.py
    ```
    This will generate the CSV files, plots, and the `accuracy_table.txt` summary file.

## 📊 Results

The models are evaluated based on accuracy. The results are saved in `accuracy_table.txt`.

## 🛠 Dependencies

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- jupyter
