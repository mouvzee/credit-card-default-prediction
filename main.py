import random
import numpy as np
import pandas as pd
import argparse

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

def main():
    parser = argparse.ArgumentParser(description="Pipeline di Credit Scoring")
    
    parser.add_argument('--dev_path', type=str, required=True, 
                        help="Path to dev.csv (es. /path/to/dev.csv)")
    parser.add_argument('--eval_path', type=str, required=True, 
                        help="Path to eval.csv (es. /path/to/eval.csv)")
    parser.add_argument('--submission_path', type=str, required=True, 
                        help="Path to save the predictions -> submission.csv (es. /path/to/submission.csv)")
    
    args = parser.parse_args()

    # 2. SEED
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)

    # THRESHOLD
    OPTIMAL_THRESHOLD = 0.56

    # 3. LOAD TRAINING DATA
    print(f"Loading training data from: {args.dev_path}")
    train_data = pd.read_csv(args.dev_path)

    X_train = train_data.drop(columns=['ID', 'default.payment.next.month'])
    y_train = train_data['default.payment.next.month']

    # 4. PREPROCESSING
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

    # 5. PIPELINE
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

    # 6. TRAINING ON COMPLETE DATASET
    print("Model training on complete dataset...")
    pipe_final.fit(X_train, y_train)

    # 7. LOAD TEST DATA AND PREDICT
    print(f"Loading test data from: {args.eval_path}")
    X_eval_full = pd.read_csv(args.eval_path)
    X_eval = X_eval_full.drop(columns=['ID']) 

    print(f"Predictions generation (threshold: {OPTIMAL_THRESHOLD})...")
    final_probs = pipe_final.predict_proba(X_eval)[:, 1]
    final_preds = (final_probs >= OPTIMAL_THRESHOLD).astype(int)

    # 8. SUBMISSION
    submission = pd.DataFrame({
        'Id': X_eval_full['ID'],
        'Predicted': final_preds
    })

    submission.to_csv(args.submission_path, index=False)
    print(f"\nFile successfully saved in: {args.submission_path}")
    print(f"{len(submission)} predictions generated.")

if __name__ == '__main__':
    main()