# Sid - Treatment Model using Random Forest Classifier function
# Note: I am a high school senior doing a summer project - Code is not for professional use

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

print("Loading Fertility data...")
# Load Fertility.csv - should be in the same folder
df = pd.read_csv('Fertility.csv')  

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Data preprocessing
print("\nPreprocessing data...")

# Encode categorical variables
label_encoders = {}
categorical_cols = ['Primary_Condition', 'Treatment_Protocol', 'Pregnancy']

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# Prepare features and target - Example: Predict Treatment Protocol
X = df[['Age']].copy()

# Add all encoded conditions
if 'Primary_Condition_encoded' in df.columns:
    X['Condition'] = df['Primary_Condition_encoded']

# Our Target: Treatment Protocol
y = df['Treatment_Protocol_encoded']

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# Train the model using Random Forest method
print("\nTraining Random Forest model...")
# model = RandomForestClassifier(n_estimators=100, random_state=42)   # Test-1
# model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced_subsample')   # Trial-2
model = RandomForestClassifier(n_estimators=100, random_state=42)   # Trial-3
model.fit(X_train, y_train)

# Evaluate and print the training score and test scores
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Training accuracy: {train_score:.2%}")
print(f"Testing accuracy: {test_score:.2%}")

# Save the model for future reference
joblib.dump(model, 'fertility_model.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')

print("\n✅ Model saved as 'fertility_model.pkl'")

# Make a prediction based on age and clinical condition
def predict_treatment(age, condition):
    """Predict treatment for a new patient"""
    # Load the previously trained model 
    model = joblib.load('fertility_model.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
        
    if condition in label_encoders['Primary_Condition'].classes_:
        condition_encoded = label_encoders['Primary_Condition'].transform([condition])[0]
    else:
        condition_encoded = 0  # Default
    
    # Prediction: Treatment Protocol for the input age and condition
    features = [[age, condition_encoded]]
    protocol_encoded = model.predict(features)[0]
    protocol = label_encoders['Treatment_Protocol'].inverse_transform([protocol_encoded])[0]
    
    return protocol

# predict and print recommended treatment protocol
def predict_print(age, condition):
    result = predict_treatment(age, condition)
    print(f"Input :: [ Age:{age}, Clinical Condition:{condition} ] ** Recommended treatment: {result}")
    return result

def predict_print_all(age):
    result = predict_print(age,"Diminished ovarian reserve")
    result = predict_print(age,"Diminished ovarian reserve; Secondary infertility")
    result = predict_print(age,"Diminished ovarian reserve; Uterine factor")
    result = predict_print(age,"Endometriosis")
    result = predict_print(age,"Endometriosis; Diminished ovarian reserve")
    result = predict_print(age,"Endometriosis; Diminished ovarian reserve; Secondary infertility")
    result = predict_print(age,"Endometriosis; Secondary infertility")
    result = predict_print(age,"Endometriosis; Tubal factor")
    result = predict_print(age,"Endometriosis; Tubal factor; Diminished ovarian reserve")
    result = predict_print(age,"Endometriosis; Tubal factor; Secondary infertility")
    result = predict_print(age,"Endometriosis; Uterine factor")
    result = predict_print(age,"Endometriosis; Uterine factor; Secondary infertility")
    result = predict_print(age,"Male factor infertility")
    result = predict_print(age,"Male factor infertility; Diminished ovarian reserve")
    result = predict_print(age,"Male factor infertility; Diminished ovarian reserve; Secondary infertility")
    result = predict_print(age,"Male factor infertility; Diminished ovarian reserve; Uterine factor")
    result = predict_print(age,"Male factor infertility; Endometriosis")
    result = predict_print(age,"Male factor infertility; Endometriosis; Diminished ovarian reserve")
    result = predict_print(age,"Male factor infertility; Endometriosis; Secondary infertility")
    result = predict_print(age,"Male factor infertility; Endometriosis; Tubal factor")
    result = predict_print(age,"Male factor infertility; Endometriosis; Uterine factor")
    result = predict_print(age,"Male factor infertility; PCOS/anovulation")
    result = predict_print(age,"Male factor infertility; PCOS/anovulation; Diminished ovarian reserve")
    result = predict_print(age,"Male factor infertility; PCOS/anovulation; Endometriosis")
    result = predict_print(age,"Male factor infertility; PCOS/anovulation; Secondary infertility")
    result = predict_print(age,"Male factor infertility; PCOS/anovulation; Tubal factor")
    result = predict_print(age,"Male factor infertility; PCOS/anovulation; Uterine factor")
    result = predict_print(age,"Male factor infertility; Secondary infertility")
    result = predict_print(age,"Male factor infertility; Tubal factor")
    result = predict_print(age,"Male factor infertility; Tubal factor; Diminished ovarian reserve")
    result = predict_print(age,"Male factor infertility; Tubal factor; Secondary infertility")
    result = predict_print(age,"Male factor infertility; Tubal factor; Uterine factor")
    result = predict_print(age,"Male factor infertility; Uterine factor")
    result = predict_print(age,"Male factor infertility; Uterine factor; Secondary infertility")
    result = predict_print(age,"PCOS/anovulation")
    result = predict_print(age,"PCOS/anovulation; Diminished ovarian reserve")
    result = predict_print(age,"PCOS/anovulation; Diminished ovarian reserve; Secondary infertility")
    result = predict_print(age,"PCOS/anovulation; Diminished ovarian reserve; Uterine factor")
    result = predict_print(age,"PCOS/anovulation; Endometriosis")
    result = predict_print(age,"PCOS/anovulation; Endometriosis; Diminished ovarian reserve")
    result = predict_print(age,"PCOS/anovulation; Endometriosis; Secondary infertility")
    result = predict_print(age,"PCOS/anovulation; Endometriosis; Tubal factor")
    result = predict_print(age,"PCOS/anovulation; Endometriosis; Uterine factor")
    result = predict_print(age,"PCOS/anovulation; Secondary infertility")
    result = predict_print(age,"PCOS/anovulation; Tubal factor")
    result = predict_print(age,"PCOS/anovulation; Tubal factor; Diminished ovarian reserve")
    result = predict_print(age,"PCOS/anovulation; Tubal factor; Secondary infertility")
    result = predict_print(age,"PCOS/anovulation; Tubal factor; Uterine factor")
    result = predict_print(age,"PCOS/anovulation; Uterine factor")
    result = predict_print(age,"PCOS/anovulation; Uterine factor; Secondary infertility")
    result = predict_print(age,"Secondary infertility")
    result = predict_print(age,"Tubal factor")
    result = predict_print(age,"Tubal factor; Diminished ovarian reserve")
    result = predict_print(age,"Tubal factor; Diminished ovarian reserve; Secondary infertility")
    result = predict_print(age,"Tubal factor; Secondary infertility")
    result = predict_print(age,"Tubal factor; Uterine factor")
    result = predict_print(age,"Tubal factor; Uterine factor; Secondary infertility")
    result = predict_print(age,"Unexplained infertility")
    result = predict_print(age,"Unexplained infertility; Diminished ovarian reserve")
    result = predict_print(age,"Unexplained infertility; Diminished ovarian reserve; Secondary infertility")
    result = predict_print(age,"Unexplained infertility; Diminished ovarian reserve; Uterine factor")
    result = predict_print(age,"Unexplained infertility; Endometriosis")
    result = predict_print(age,"Unexplained infertility; Endometriosis; Diminished ovarian reserve")
    result = predict_print(age,"Unexplained infertility; Endometriosis; Secondary infertility")
    result = predict_print(age,"Unexplained infertility; Endometriosis; Tubal factor")
    result = predict_print(age,"Unexplained infertility; Endometriosis; Uterine factor")
    result = predict_print(age,"Unexplained infertility; Male factor infertility")
    result = predict_print(age,"Unexplained infertility; Male factor infertility; Diminished ovarian reserve")
    result = predict_print(age,"Unexplained infertility; Male factor infertility; Endometriosis")
    result = predict_print(age,"Unexplained infertility; Male factor infertility; PCOS/anovulation")
    result = predict_print(age,"Unexplained infertility; Male factor infertility; Secondary infertility")
    result = predict_print(age,"Unexplained infertility; Male factor infertility; Tubal factor")
    result = predict_print(age,"Unexplained infertility; Male factor infertility; Uterine factor")
    result = predict_print(age,"Unexplained infertility; PCOS/anovulation")
    result = predict_print(age,"Unexplained infertility; PCOS/anovulation; Diminished ovarian reserve")
    result = predict_print(age,"Unexplained infertility; PCOS/anovulation; Endometriosis")
    result = predict_print(age,"Unexplained infertility; PCOS/anovulation; Secondary infertility")
    result = predict_print(age,"Unexplained infertility; PCOS/anovulation; Tubal factor")
    result = predict_print(age,"Unexplained infertility; PCOS/anovulation; Uterine factor")
    result = predict_print(age,"Unexplained infertility; Secondary infertility")
    result = predict_print(age,"Unexplained infertility; Tubal factor")
    result = predict_print(age,"Unexplained infertility; Tubal factor; Diminished ovarian reserve")
    result = predict_print(age,"Unexplained infertility; Tubal factor; Secondary infertility")
    result = predict_print(age,"Unexplained infertility; Tubal factor; Uterine factor")
    result = predict_print(age,"Unexplained infertility; Uterine factor")
    result = predict_print(age,"Unexplained infertility; Uterine factor; Secondary infertility")
    result = predict_print(age,"Uterine factor")
    result = predict_print(age,"Uterine factor; Secondary infertility")
    return result


# Test Runs
result = predict_print(30, "PCOS/anovulation") # Predict Treatment Protocol for given age and given condition.
result = predict_print_all(30) # Predict Treatment Protocol for given age and all conditions.

