import random
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# SEED
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DEV_PATH = './dev.csv'
EVAL_PATH = './eval.csv'

# LOAD TRAINING DATA
train_data = pd.read_csv(DEV_PATH)

X_train = train_data.drop(columns=['ID', 'default.payment.next.month'])
y_train = train_data['default.payment.next.month']

# PREPROCESSING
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

# PIPELINE
pipe_hgb = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', HistGradientBoostingClassifier(random_state=SEED))
])

# CROSS-VALIDATION
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# GRID SEARCH
param_grid_hgb = {
    'classifier__max_iter': [100, 200],
    'classifier__learning_rate': [0.01, 0.05, 0.1],
    'classifier__max_leaf_nodes': [15, 31],
    'classifier__class_weight': ['balanced'] 
}

grid_hgb = GridSearchCV(pipe_hgb, param_grid_hgb, scoring='f1_macro', cv=CV, n_jobs=-1, verbose=1)
grid_hgb.fit(X_train, y_train)

print('HGB best f1-macro:', round(grid_hgb.best_score_, 6))
print('HGB best Parameters:', grid_hgb.best_params_)