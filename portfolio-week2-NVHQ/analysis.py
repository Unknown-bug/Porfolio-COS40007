
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.preprocessing import MinMaxScaler
import os

# --- Configuration ---
INPUT_FILE = r'd:\workspace\COS40007\Theme3\data_02_07_2019-26-06-2020\good.csv'
OUTPUT_DIR = r'd:\workspace\COS40007\portfolio-week2-NVHQ'
TARGET_COL = 'TFE Production solids PV'
# Select features to work with (7 continuous + 1 discrete)
# Based on inspection, we select 7 sensor PVs and 1 discrete-like variable
CONTINUOUS_FEATS = [
    'FFTE Feed solids PV', 
    'FFTE Steam pressure PV', 
    'TFE Input flow PV', 
    'TFE Vacuum pressure PV', 
    'TFE Steam pressure PV', 
    'TFE Level', 
    'FFTE Feed flow rate PV'
]
DISCRETE_FEAT = 'TFE Product out temperature' # Treating as "Age" equivalent

# Ensure output dir exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 1. Load Data ---
print("Loading data...")
df = pd.read_csv(INPUT_FILE)
print(f"Initial shape: {df.shape}")

# Drop rows with missing values in our relevant columns
relevant_cols = CONTINUOUS_FEATS + [DISCRETE_FEAT, TARGET_COL]
df = df[relevant_cols].dropna()
print(f"Shape after dropping NaNs: {df.shape}")

# --- 2. Class Labeling (Activity 1) ---
# Goal: 5 labels, balanced distribution. Using qcut for balance.
print("Creating class labels...")
df['Target_Label'] = pd.qcut(df[TARGET_COL], q=5, labels=[1, 2, 3, 4, 5])
print("Class distribution:")
print(df['Target_Label'].value_counts())

# Save converted_production.csv (Model 1 Data)
# Note: Instructions say "converted... (all features without normalisation)". 
# We'll use our selected subset + Label for clarity, fitting the "Age" logic.
# Map DISCRETE_FEAT to categorical codes if needed, or keep as int.
# Let's simple-map discrete feature to 0..N for 'Categorical conversion' req
df['Age_Cat'] = df[DISCRETE_FEAT].astype('category').cat.codes

model1_df = df[CONTINUOUS_FEATS + ['Age_Cat', 'Target_Label']].copy()
model1_df.to_csv(os.path.join(OUTPUT_DIR, 'converted_production.csv'), index=False)

# --- 3. Feature Engineering (Activity 2) ---

# Normalisation (MinMax) of 7 continuous features
scaler = MinMaxScaler()
df_norm = df.copy()
df_norm[CONTINUOUS_FEATS] = scaler.fit_transform(df[CONTINUOUS_FEATS])

# Save normalised_production.csv (Model 2 Data)
model2_df = df_norm[CONTINUOUS_FEATS + ['Age_Cat', 'Target_Label']].copy()
model2_df.to_csv(os.path.join(OUTPUT_DIR, 'normalised_production.csv'), index=False)

# Composite Features
# 1. (feat1 * feat2) ~ Covariance proxy
# 2. (feat3 * feat4)
# 3. (feat5 * feat6)
# 4. (feat7 + feat1)
print("Creating composite features...")
df_eng = df_norm.copy()
df_eng['Comp1'] = df_eng[CONTINUOUS_FEATS[0]] * df_eng[CONTINUOUS_FEATS[1]]
df_eng['Comp2'] = df_eng[CONTINUOUS_FEATS[2]] * df_eng[CONTINUOUS_FEATS[3]]
df_eng['Comp3'] = df_eng[CONTINUOUS_FEATS[4]] * df_eng[CONTINUOUS_FEATS[5]]
df_eng['Comp4'] = df_eng[CONTINUOUS_FEATS[6]] + df_eng[CONTINUOUS_FEATS[0]]

# Save features_production.csv (Model 3 Data)
# All normalized + discrete + composites + label
cols_model3 = CONTINUOUS_FEATS + ['Age_Cat', 'Comp1', 'Comp2', 'Comp3', 'Comp4', 'Target_Label']
model3_df = df_eng[cols_model3].copy()
model3_df.to_csv(os.path.join(OUTPUT_DIR, 'features_production.csv'), index=False)

# --- 4. Feature Selection (Activity 3) ---
# "Drop other features... keep 4 composite". 
# We'll keep Age_Cat + 4 Composites
cols_model4 = ['Age_Cat', 'Comp1', 'Comp2', 'Comp3', 'Comp4', 'Target_Label']
model4_df = df_eng[cols_model4].copy()
model4_df.to_csv(os.path.join(OUTPUT_DIR, 'selected_feature_production.csv'), index=False)

# Selected Converted (Model 5 Data)
# Strong features only (Raw). Let's pick 3 "Strong" + Age
# Arbitrary selection of strong features for this demo:
STRONG_FEATS = [CONTINUOUS_FEATS[0], CONTINUOUS_FEATS[1], CONTINUOUS_FEATS[2]]
cols_model5 = STRONG_FEATS + ['Age_Cat', 'Target_Label']
model5_df = df[cols_model5].copy()
model5_df.to_csv(os.path.join(OUTPUT_DIR, 'selected_converted_production.csv'), index=False)


# --- 5. Model Development (Activity 4) ---
def train_eval(dataframe, name):
    X = dataframe.drop('Target_Label', axis=1)
    y = dataframe['Target_Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    acc = metrics.accuracy_score(y_test, y_pred)
    return acc

results = {}
results['Model 1 (Raw All)'] = train_eval(model1_df, 'Model 1')
results['Model 2 (Norm All)'] = train_eval(model2_df, 'Model 2')
results['Model 3 (Norm + Comp)'] = train_eval(model3_df, 'Model 3')
results['Model 4 (Sel Comp)'] = train_eval(model4_df, 'Model 4')
results['Model 5 (Sel Raw)'] = train_eval(model5_df, 'Model 5')

# --- 6. Summary ---
print("\n--- Model Comparison ---")
for k, v in results.items():
    print(f"{k}: {v*100:.2f}%")

with open(os.path.join(OUTPUT_DIR, 'accuracy_table.txt'), 'w') as f:
    f.write("Model Comparison\n")
    for k, v in results.items():
        f.write(f"{k}: {v*100:.2f}%\n")

# --- 7. Plots ---
plt.figure()
df['Target_Label'].value_counts().sort_index().plot(kind='bar')
plt.title('Class Distribution')
plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))

plt.figure(figsize=(10,8))
sns.heatmap(df_eng.corr(), annot=False)
plt.title('Correlation Heatmap')
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation.png'))

print("Done. Files saved to", OUTPUT_DIR)
