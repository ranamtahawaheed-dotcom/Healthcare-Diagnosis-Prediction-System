import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib

# Load dataset
df = pd.read_csv('Healthcare_dataset.csv')

print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")

# Check missing values
null_counts = df.isnull().sum()
print(f"\nNull values: {null_counts.sum()}")

if null_counts.sum() > 0:
    print("Removing rows with null values...")
    df = df.dropna()
else:
    print("No missing values found. Dataset is clean.")

# Check class distribution
print("\nOriginal Disease Distribution:")
disease_counts = df['Medical Condition'].value_counts()
for disease, count in disease_counts.items():
    percentage = (count / len(df)) * 100
    print(f"   {disease}: {count} patients ({percentage:.1f}%)")

print(f"\nTotal diseases: {df['Medical Condition'].nunique()}")

# Select features and target
feature_columns = ['Age', 'Billing Amount', 'Gender', 'Blood Type', 'Admission Type', 'Test Results']
X = df[feature_columns]
y = df['Medical Condition']

print(f"\nFeatures selected: {feature_columns}")
print(f"Target: Medical Condition (ORIGINAL)")
print(f"Input shape: {X.shape}")
print(f"Output shape: {y.shape}")

# Encode categorical variables
le_gender = LabelEncoder()
le_blood = LabelEncoder()
le_admission = LabelEncoder()
le_test = LabelEncoder()
le_disease = LabelEncoder()

X['Gender'] = le_gender.fit_transform(X['Gender'])
X['Blood Type'] = le_blood.fit_transform(X['Blood Type'])
X['Admission Type'] = le_admission.fit_transform(X['Admission Type'])
X['Test Results'] = le_test.fit_transform(X['Test Results'])
y_encoded = le_disease.fit_transform(y)

print("\nEncoding complete!")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

print(f"\nTraining set: {X_train.shape[0]} samples (80%)")
print(f"Testing set: {X_test.shape[0]} samples (20%)")

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel training complete!")

# Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\nMODEL PERFORMANCE")
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_disease.classes_))

# Feature importance
print("\nFeature Importance:")
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance.iterrows():
    print(f"   {row['Feature']}: {row['Importance']*100:.2f}%")

# Save model and encoders
joblib.dump(model, 'model.pkl')
joblib.dump(le_gender, 'le_gender.pkl')
joblib.dump(le_blood, 'le_blood.pkl')
joblib.dump(le_admission, 'le_admission.pkl')
joblib.dump(le_test, 'le_test.pkl')
joblib.dump(le_disease, 'le_disease.pkl')
