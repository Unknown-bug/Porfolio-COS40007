
# Portfolio Week 3 & Studio 3

This repository contains the machine learning solution for **COS40007 Portfolio Assessment 2** (Week 3) and **Studio 3**.

## Project Content
- `colab_notebook.ipynb`: The main Jupyter Notebook containing all data collection, processing, and model training logic.
- `report.md`: The final assessment report summarizing the results.
- `ampc/`: Directory for Studio 3 dataset (`w1.csv` - `w4.csv`).
- `ampc2/`: Directory for Portfolio Week 3 dataset (`Boning.csv`, `Slicing.csv`).

## How to Run
The entire analysis is self-contained in `colab_notebook.ipynb`.

1.  **Open in Google Colab**:
    - Upload `colab_notebook.ipynb` to Google Colab.
    - Connect to a runtime.

2.  **Upload Data**:
    - Upload the following files to the Colab files section (root directory):
        - `Boning.csv` and `Slicing.csv` (from `ampc2/`)
        - `w1.csv`, `w2.csv`, `w3.csv`, `w4.csv` (from `ampc/ampc/`)

3.  **Run All Cells**:
    - Execute the notebook from top to bottom.
    - The notebook will:
        - Install dependencies (`scikit-learn`, `pandas`, `scipy`).
        - Process the data according to Student ID requirements.
        - Train all SVM and comparison models.
        - Print the accuracy scores used in `report.md`.

## Assignment Details
- **Student ID Ending**: `8`
- **Features**: Right Toe & Left Toe (x, y, z)
- **Aggregation**: 1-minute window statistics (Mean, Std, Min, Max, AUC, Peaks).
- **Models**: SVM (RBF), SGD, Random Forest, MLP.
