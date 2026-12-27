import random
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import f1_score

# 1. SEED
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DEV_PATH = './dev.csv'
EVAL_PATH = './eval.csv'

# 2. LOAD TRAINING DATA
train_data = pd.read_csv(DEV_PATH)

X_train = train_data.drop(columns=['ID', 'default.payment.next.month'])
y_train = train_data['default.payment.next.month']

# 3. PREPROCESSING
categorical_cols = ['SEX', 'MARRIAGE']
numerical_cols = ['LIMIT_BAL', 'AGE',
                  'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
                  'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
scale_cols = numerical_cols + ['EDUCATION', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']

preprocessor = ColumnTransformer(
    transformers=[
        ('scale', StandardScaler(), scale_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),
    ],
    remainder='passthrough'
)

# 4. PIPELINE
pipe_final = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=10,
        class_weight='balanced',
        criterion='entropy',
        random_state=SEED,
        n_jobs=-1
    ))
])

# BEST THRESHOLD SEARCH
print("--> Starting threshold optimization using 5-fold CV...")
oof_probs = cross_val_predict(pipe_final, X_train, y_train, cv=5, method='predict_proba', n_jobs=-1)[:, 1]

best_threshold = 0.5
best_f1 = 0.0

# Iterate over potential thresholds to find the one that maximizes Macro F1 score
for thresh in np.arange(0.20, 0.81, 0.01):
    score = f1_score(y_train, (oof_probs >= thresh).astype(int), average='macro')
    if score > best_f1:
        best_f1 = score
        best_threshold = thresh

print(f"--> Best threshold found: {best_threshold:.2f} (Macro F1 CV: {best_f1:.4f})")
