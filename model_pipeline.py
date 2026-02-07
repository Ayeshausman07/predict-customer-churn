# model_training.py (updated version)
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import os
import warnings
warnings.filterwarnings('ignore')

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Load data
customer = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(f"Dataset loaded: {customer.shape[0]} rows, {customer.shape[1]} columns")

# Check for missing values
print("\nMissing values:")
print(customer.isnull().sum())

# Handle TotalCharges column - it might have empty strings
customer['TotalCharges'] = pd.to_numeric(customer['TotalCharges'], errors='coerce')
print(f"\nRows with missing TotalCharges: {customer['TotalCharges'].isnull().sum()}")
# Fill missing TotalCharges with 0
customer['TotalCharges'].fillna(0, inplace=True)

# Convert Churn to binary (fix the warning)
customer["Churn"] = customer["Churn"].map({"Yes": 1, "No": 0})
# Or use this alternative to avoid warning:
# customer["Churn"] = np.where(customer["Churn"] == "Yes", 1, 0)

print(f"\nChurn distribution:")
print(customer["Churn"].value_counts())
print(f"Churn rate: {customer['Churn'].mean()*100:.2f}%")

# Identify numerical columns (excluding customerID)
numerical_columns = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']

# Encode categorical columns
object_columns = customer.select_dtypes(include="object").columns
print(f"\nCategorical columns to encode: {list(object_columns)}")

encoders = {}

for col in object_columns:
    if col != "customerID":  # Exclude customerID
        le = LabelEncoder()
        customer[col] = le.fit_transform(customer[col].astype(str))  # Convert to string first
        encoders[col] = le
        print(f"Encoded {col}: {len(le.classes_)} unique values")

# Save customerID separately if needed
customer_ids = customer['customerID'].copy()

# Prepare features and target (EXCLUDE customerID)
X = customer.drop(["Churn", "customerID"], axis=1)  # Drop both Churn and customerID
y = customer["Churn"]

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"\nTraining set class distribution:")
print(y_train.value_counts())
print("Proportions:")
print(y_train.value_counts(normalize=True))

# Apply SMOTE
print("\nApplying SMOTE...")
smote = SMOTE(random_state=42, k_neighbors=1)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"After SMOTE - Training set: {X_train_smote.shape}")
print("SMOTE class distribution:")
print(pd.Series(y_train_smote).value_counts())

# Train Random Forest with best parameters
print("\n" + "="*50)
print("Training Random Forest Model...")
print("="*50)

best_rfc = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,  # Use all CPU cores
    class_weight='balanced'  # Add class weight balancing
)

best_rfc.fit(X_train_smote, y_train_smote)

# Evaluate on test set
print("\nEvaluating on test set...")
y_test_pred = best_rfc.predict(X_test)
y_test_pred_proba = best_rfc.predict_proba(X_test)[:, 1]

print("\n" + "="*50)
print("Model Evaluation Results")
print("="*50)

# Calculate metrics
accuracy = accuracy_score(y_test, y_test_pred)
roc_auc = roc_auc_score(y_test, y_test_pred_proba)
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

print(f"\nTest Accuracy: {accuracy:.4f}")
print(f"Test AUC Score: {roc_auc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_test_pred)
print(cm)

# Print confusion matrix in a nicer format
print("\nConfusion Matrix (Formatted):")
print(" " * 20 + "Predicted")
print(" " * 20 + "No Churn   Churn")
print(" " * 12 + "-" * 25)
print(f"Actual No Churn | {cm[0,0]:^8} {cm[0,1]:^8}")
print(f"Actual Churn    | {cm[1,0]:^8} {cm[1,1]:^8}")

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=['No Churn', 'Churn']))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': best_rfc.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# Visualize feature importance
print("\nFeature Importance (Visual):")
top_features = feature_importance.head(10)
for _, row in top_features.iterrows():
    bar_length = int(row['importance'] * 100)
    print(f"{row['feature'][:20]:20} | {'█' * bar_length} ({row['importance']:.4f})")

# Save the trained model
print("\n" + "="*50)
print("Saving model and related files...")
print("="*50)

with open("models/churn_model.pkl", "wb") as f:
    pickle.dump(best_rfc, f)

# Save the feature names for reference
feature_names = list(X.columns)
with open("models/feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

# Save encoders
with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

# Save the scalers/info for numerical columns
numerical_info = {
    'numerical_columns': numerical_columns,
    'customerID_column': 'customerID',  # Save info about excluded column
    'model_metrics': {
        'accuracy': float(accuracy),
        'roc_auc': float(roc_auc),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1)
    }
}
with open("models/numerical_info.pkl", "wb") as f:
    pickle.dump(numerical_info, f)

# Save a sample of the test predictions for analysis
test_results = pd.DataFrame({
    'actual': y_test,
    'predicted': y_test_pred,
    'probability': y_test_pred_proba
})
test_results.to_csv("models/test_predictions.csv", index=False)

print("\n" + "="*50)
print("Model saved successfully!")
print("="*50)
print("\n📁 Saved files in 'models' directory:")
print("✅ 1. churn_model.pkl - Trained Random Forest model")
print("✅ 2. label_encoders.pkl - Label encoders for categorical features")
print("✅ 3. feature_names.pkl - Feature names in correct order")
print("✅ 4. numerical_info.pkl - Information about numerical columns")
print("✅ 5. test_predictions.csv - Test set predictions for analysis")

print("\n" + "="*50)
print("📊 Model Performance Summary")
print("="*50)
print(f"✅ Accuracy: {accuracy:.2%}")
print(f"✅ AUC Score: {roc_auc:.2%}")
print(f"✅ Precision (Churn): {precision:.2%}")
print(f"✅ Recall (Churn): {recall:.2%}")
print(f"✅ F1-Score: {f1:.2%}")
print(f"\n✅ Model correctly predicts {accuracy:.1%} of customers")
print(f"✅ Good at identifying {recall:.1%} of actual churners")
print(f"✅ When predicting churn, {precision:.1%} are correct")

# Additional analysis
print("\n" + "="*50)
print("🔍 Additional Insights")
print("="*50)

# Calculate churn rate in test set
test_churn_rate = y_test.mean()
print(f"Churn rate in test set: {test_churn_rate:.2%}")

# Top 3 most important features
top_3_features = feature_importance.head(3)['feature'].tolist()
print(f"Top 3 most important features: {', '.join(top_3_features)}")

# Predict churn probability distribution
print("\nChurn probability distribution in test set:")
print(f"Min probability: {y_test_pred_proba.min():.2%}")
print(f"Max probability: {y_test_pred_proba.max():.2%}")
print(f"Mean probability: {y_test_pred_proba.mean():.2%}")
print(f"Median probability: {np.median(y_test_pred_proba):.2%}")

# Save training summary
summary = f"""
Model Training Summary
=====================
Dataset: {customer.shape[0]} rows, {customer.shape[1]} columns
Churn Rate: {customer['Churn'].mean():.2%}
Test Set Size: {len(y_test)} samples ({len(y_test)/len(y):.1%} of total)
Training Set (after SMOTE): {len(y_train_smote)} samples

Model: RandomForestClassifier
- n_estimators: 200
- max_depth: None
- min_samples_split: 2
- min_samples_leaf: 1
- class_weight: balanced

Performance Metrics:
- Accuracy: {accuracy:.4f} ({accuracy:.2%})
- AUC Score: {roc_auc:.4f} ({roc_auc:.2%})
- Precision: {precision:.4f} ({precision:.2%})
- Recall: {recall:.4f} ({recall:.2%})
- F1-Score: {f1:.4f} ({f1:.2%})

Top Features:
{feature_importance.head(5).to_string()}

Confusion Matrix:
[[{cm[0,0]} {cm[0,1]}]
 [{cm[1,0]} {cm[1,1]}]]
"""

with open("models/training_summary.txt", "w") as f:
    f.write(summary)

print("\n📝 Training summary saved to models/training_summary.txt")
print("\n🎉 Model training completed successfully! Ready for deployment.")