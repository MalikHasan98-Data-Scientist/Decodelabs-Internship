# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
import joblib
import json
from datetime import datetime
warnings.filterwarnings('ignore')

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('Dataset for Data Analytics - Sheet1.csv')

# Display basic info
print(f"Dataset shape: {df.shape}")
print(f"\nColumn names: {df.columns.tolist()}")

# Create a synthetic fraud indicator based on suspicious patterns
def create_fraud_indicator(dataframe):
    """
    Create synthetic fraud labels based on suspicious transaction patterns.
    """
    fraud_conditions = (
        # High value orders with certain payment methods
        ((dataframe['TotalPrice'] > dataframe['TotalPrice'].quantile(0.9)) & 
         (dataframe['PaymentMethod'].isin(['Cash', 'Gift Card']))) |
        
        # Multiple items but cancelled/returned status
        ((dataframe['ItemsInCart'] > 7) & 
         (dataframe['OrderStatus'].isin(['Cancelled', 'Returned']))) |
        
        # Unusual quantity and price combinations
        ((dataframe['Quantity'] > 4) & 
         (dataframe['UnitPrice'] < dataframe['UnitPrice'].quantile(0.1))) |
        
        # Specific referral sources with high-value transactions
        ((dataframe['ReferralSource'] == 'Referral') & 
         (dataframe['TotalPrice'] > dataframe['TotalPrice'].quantile(0.85)))
    )
    
    # Add some randomness to make it more realistic
    np.random.seed(42)
    random_noise = np.random.random(len(dataframe)) < 0.02  # 2% random fraud
    
    return (fraud_conditions | random_noise).astype(int)

# Create the fraud target variable
print("\nCreating fraud indicator based on transaction patterns...")
df['IsFraud'] = create_fraud_indicator(df)

# Check class distribution
fraud_count = df['IsFraud'].value_counts()
print(f"\nClass distribution:")
print(f"Non-fraudulent: {fraud_count[0]} ({fraud_count[0]/len(df)*100:.2f}%)")
print(f"Fraudulent: {fraud_count[1]} ({fraud_count[1]/len(df)*100:.2f}%)")

# Feature Engineering
print("\nEngineering features...")

# Convert Date to datetime and extract features
df['Date'] = pd.to_datetime(df['Date'])
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

# Encode categorical variables
label_encoders = {}
categorical_cols = ['PaymentMethod', 'OrderStatus', 'ReferralSource', 'Product']

for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Select features for modeling
feature_cols = [
    'Quantity', 'UnitPrice', 'ItemsInCart', 'TotalPrice',
    'DayOfWeek', 'Month', 'Year',
    'PaymentMethod_encoded', 'OrderStatus_encoded', 
    'ReferralSource_encoded', 'Product_encoded'
]

X = df[feature_cols].copy()
y = df['IsFraud'].copy()

# Handle any missing values
X = X.fillna(X.median())

print(f"Features used: {feature_cols}")
print(f"Feature matrix shape: {X.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Apply SMOTE to handle class imbalance
print("\nApplying SMOTE for oversampling...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"Training set after SMOTE:")
print(f"  Non-fraudulent: {sum(y_train_resampled == 0)}")
print(f"  Fraudulent: {sum(y_train_resampled == 1)}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# Store results
results = {}
all_predictions = {}

# Function to evaluate model performance
def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model using precision, recall, and ROC-AUC"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Fraud', 'Fraud']))
    
    return {
        'model': model_name,
        'precision': precision,
        'recall': recall,
        'roc_auc': roc_auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }

# Train and evaluate Logistic Regression
print("\n" + "="*60)
print("Training Logistic Regression...")
print("="*60)

# Define parameter grid for Logistic Regression
log_param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['lbfgs'],
    'max_iter': [1000]
}

log_reg = LogisticRegression(random_state=42)
log_grid_search = GridSearchCV(
    log_reg, log_param_grid, 
    cv=5, scoring='roc_auc', 
    n_jobs=-1, verbose=1
)

log_grid_search.fit(X_train_scaled, y_train_resampled)
print(f"Best Logistic Regression parameters: {log_grid_search.best_params_}")

log_results = evaluate_model(
    log_grid_search.best_estimator_, 
    X_test_scaled, y_test, 
    "Logistic Regression"
)

results['Logistic Regression'] = log_results
all_predictions['Logistic Regression'] = {
    'predictions': log_results['predictions'].tolist(),
    'probabilities': log_results['probabilities'].tolist()
}

# Save Logistic Regression model
joblib.dump(log_grid_search.best_estimator_, 'logistic_regression_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\n✓ Saved: logistic_regression_model.pkl")
print("✓ Saved: scaler.pkl")

# Train and evaluate Random Forest
print("\n" + "="*60)
print("Training Random Forest...")
print("="*60)

# Define parameter grid for Random Forest
rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'random_state': [42]
}

rf = RandomForestClassifier(random_state=42)
rf_grid_search = GridSearchCV(
    rf, rf_param_grid, 
    cv=5, scoring='roc_auc', 
    n_jobs=-1, verbose=1
)

rf_grid_search.fit(X_train_scaled, y_train_resampled)
print(f"Best Random Forest parameters: {rf_grid_search.best_params_}")

rf_results = evaluate_model(
    rf_grid_search.best_estimator_, 
    X_test_scaled, y_test, 
    "Random Forest"
)

results['Random Forest'] = rf_results
all_predictions['Random Forest'] = {
    'predictions': rf_results['predictions'].tolist(),
    'probabilities': rf_results['probabilities'].tolist()
}

# Save Random Forest model
joblib.dump(rf_grid_search.best_estimator_, 'random_forest_model.pkl')
print("\n✓ Saved: random_forest_model.pkl")

# Compare models
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

results_df = pd.DataFrame([
    {
        'Model': log_results['model'],
        'Precision': log_results['precision'],
        'Recall': log_results['recall'],
        'ROC-AUC': log_results['roc_auc']
    },
    {
        'Model': rf_results['model'],
        'Precision': rf_results['precision'],
        'Recall': rf_results['recall'],
        'ROC-AUC': rf_results['roc_auc']
    }
])

print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv('model_comparison.csv', index=False)
print("\n✓ Saved: model_comparison.csv")

# Determine best model based on ROC-AUC
best_model_name = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
best_model_results = results_df[results_df['ROC-AUC'] == results_df['ROC-AUC'].max()].iloc[0]

print(f"\n{'='*60}")
print(f"BEST MODEL: {best_model_name}")
print(f"{'='*60}")
print(f"Precision: {best_model_results['Precision']:.4f}")
print(f"Recall: {best_model_results['Recall']:.4f}")
print(f"ROC-AUC: {best_model_results['ROC-AUC']:.4f}")

# Feature importance for Random Forest
print("\nFeature Importance (Random Forest):")
best_rf_model = rf_grid_search.best_estimator_
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': best_rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.to_string(index=False))

# Save feature importance
feature_importance.to_csv('feature_importance.csv', index=False)
print("\n✓ Saved: feature_importance.csv")

# Save test set predictions
test_indices = X_test.index.tolist()
predictions_df = pd.DataFrame({
    'OrderID': df.loc[test_indices, 'OrderID'].values,
    'Actual_Fraud': y_test.values,
    'LR_Prediction': log_results['predictions'],
    'LR_Probability': log_results['probabilities'],
    'RF_Prediction': rf_results['predictions'],
    'RF_Probability': rf_results['probabilities']
})

predictions_df.to_csv('test_predictions.csv', index=False)
print("✓ Saved: test_predictions.csv")

# Save detailed metrics report
metrics_report = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'dataset_info': {
        'total_records': len(df),
        'features_used': feature_cols,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'class_distribution_before_smote': {
            'non_fraud': int(fraud_count[0]),
            'fraud': int(fraud_count[1])
        }
    },
    'models': {
        'Logistic Regression': {
            'best_params': log_grid_search.best_params_,
            'precision': float(log_results['precision']),
            'recall': float(log_results['recall']),
            'roc_auc': float(log_results['roc_auc']),
            'confusion_matrix': log_results['confusion_matrix']
        },
        'Random Forest': {
            'best_params': rf_grid_search.best_params_,
            'precision': float(rf_results['precision']),
            'recall': float(rf_results['recall']),
            'roc_auc': float(rf_results['roc_auc']),
            'confusion_matrix': rf_results['confusion_matrix']
        }
    },
    'best_model': best_model_name,
    'best_model_performance': {
        'precision': float(best_model_results['Precision']),
        'recall': float(best_model_results['Recall']),
        'roc_auc': float(best_model_results['ROC-AUC'])
    }
}

with open('model_metrics_report.json', 'w') as f:
    json.dump(metrics_report, f, indent=2)
print("✓ Saved: model_metrics_report.json")

# Save label encoders for future use
joblib.dump(label_encoders, 'label_encoders.pkl')
print("✓ Saved: label_encoders.pkl")

print("\n" + "="*60)
print("Pipeline completed successfully!")
print("="*60)
print("\nOutput files generated:")
print("  1. logistic_regression_model.pkl - Trained LR model")
print("  2. random_forest_model.pkl - Trained RF model")
print("  3. scaler.pkl - Feature scaler")
print("  4. label_encoders.pkl - Categorical encoders")
print("  5. model_comparison.csv - Model performance comparison")
print("  6. feature_importance.csv - Feature importance scores")
print("  7. test_predictions.csv - Predictions on test set")
print("  8. model_metrics_report.json - Detailed metrics report")
print("="*60)