# Portfolio Assessment 2 – Systematic Approach to Develop ML Model 
**Student Name:** Nguyen Van Huy Quang 
**Student ID:** SWS00658
**Studio Class:** COS40007.1

## 1. Summary Table of Studio 3: Activity 6 *(Evaluation of SVM models with different configurations)*
| SVM Model Configuration | Accuracy (Train-Test Split) |
| :--- | :--- |
| **Original Features** | 91.40% |
| **Hyperparameter Tuning (RBF Kernel)** | 91.97% |
| **Feature Selection (Top 10)** | 88.59% |
| **PCA (Top 10 Components)** | 90.31% |

---

## 2. Summary Table of Studio 3: Activity 7 *(Comparison of different ML Classifiers)*
| Model | Accuracy (Train-Test Split) |
| :--- | :--- |
| **SVM (Best Config)** | 91.97% |
| **SGD Classifier** | 89.28% |
| **Random Forest** | 92.86% |
| **MLP (Neural Network)** | 90.86% |

---

## 3. Portfolio Week 3 System Development

### Step 1: Data Collection
**Columns Selected (Student ID Ends with 8):**
- **Sensor Set 1:** Right Toe (x, y, z)
- **Sensor Set 2:** Left Toe (x, y, z)
- **Target Classes:** Boning (0), Slicing (1)

**Source Code & Data:**
- **Source Code:** [colab_notebook.ipynb](colab_notebook.ipynb) (Cell: "Setup" and "Portfolio Pipeline")
- **Data Link:** Loaded from `Boning.csv` and `Slicing.csv` in notebook.

---

### Step 2: Create Composite Columns
**Features Created:**
- Calculated per-frame for both Right Toe and Left Toe sensors:
    - RMS_xy, RMS_yz, RMS_zx, RMS_xyz
    - Roll, Pitch
- **Total:** 12 composite features added.

**Source Code & Data:**
- **Source Code:** [colab_notebook.ipynb](colab_notebook.ipynb) (Cell: "Feature Engineering Functions")

---

### Step 3: Data Pre-processing
**Strategy:**
- **Aggregation Window:** 1 Minute (60 Frames)
- **Statistical Features Computed:** Mean, Standard Deviation, Minimum, Maximum, AUC (Area Under Curve), Number of Peaks.
- **Total Features:** 108 features (18 columns × 6 statistics).

**Source Code & Data:**
- **Source Code:** [colab_notebook.ipynb](colab_notebook.ipynb) (Cell: "Feature Engineering Functions" - `aggregate_features`)

---

### Step 4: Training (Outcome Summary Tables)

#### Table A: SVM Performance with Optimization
| SVM Configuration | Accuracy |
| :--- | :--- |
| **Original Features (108)** | 89.75% |
| **Hyperparameter Tuning** | 89.75% |
| **Feature Selection (Top 10)** | 83.66% |
| **PCA (Top 10)** | 86.98% |

#### Table B: Overall Model Comparison
| Classifier | Accuracy |
| :--- | :--- |
| **SVM (Support Vector Machine)** | 89.75% |
| **SGD (Stochastic Gradient Descent)** | 85.87% |
| **Random Forest** | 87.81% |
| **MLP (Multi-Layer Perceptron)** | **90.86%** |

---

### Step 5: Model Selection
1. **Which SVM model performs best?**
The SVM with **Original Features (and Tuned)** performed best (89.75%). Reducing dimensions via PCA or Feature Selection caused a loss of information critical for distinguishing between boning and slicing movements in this specific dataset.

2. **Which ML model overall performs best?**
**MLP (Neural Network)** is selected as the best model (90.86%) because it effectively captures the complex, non-linear relationships in the calculated statistical features better than the linear (SGD) or ensemble (Random Forest) approaches for this activity recognition task.
