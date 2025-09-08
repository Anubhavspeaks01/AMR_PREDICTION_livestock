import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib


file_path = r'C:\Users\singh\Downloads\livestock_amr_dataset_1000_samples.csv'

df = pd.read_csv(file_path)
df = df.drop(columns=['id'])


label_encoder = LabelEncoder()
df['amrRiskLevel'] = label_encoder.fit_transform(df['amrRiskLevel'])

categorical_cols = [
    'animalType', 'farmType', 'vaccinationStatus', 'feedType',
    'housingCondition', 'region', 'season', 'antibioticClassUsed', 'resistancePattern'
]

df_encoded = pd.get_dummies(df, columns=categorical_cols)
X = df_encoded.drop('amrRiskLevel', axis=1)
y = df_encoded['amrRiskLevel']


joblib.dump(X.columns.tolist(), 'training_columns.pkl')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42, n_estimators=100)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model trained successfully with accuracy: {accuracy:.4f}")

joblib.dump(model, 'amr_risk_model.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')


def predict_amr_risk():
    print("\nEnter input values to predict AMR Risk Level:")
    user_input = {
        'age': int(input("Age: ")),
        'weight': int(input("Weight: ")),
        'farmSize': int(input("Farm Size: ")),
        'previousInfections': int(input("Previous Infections: ")),
        'treatmentDuration': int(input("Treatment Duration: ")),
        'dosage': int(input("Dosage: ")),
        'timeSinceLastTreatment': int(input("Time Since Last Treatment: ")),
        'previousTreatments': int(input("Previous Treatments: ")),
        'animalType': input("Animal Type (e.g., Goat, Pig, Cattle): "),
        'farmType': input("Farm Type (e.g., Semi-intensive, Intensive, Extensive): "),
        'vaccinationStatus': input("Vaccination Status (Vaccinated / Not Vaccinated / Partially Vaccinated): "),
        'feedType': input("Feed Type (e.g., Commercial, Pasture, Organic, Mixed): "),
        'housingCondition': input("Housing Condition (Outdoor / Indoor / Mixed): "),
        'region': input("Region (e.g., Central, North, South, East, West): "),
        'season': input("Season (Summer / Winter / Autumn / Spring): "),
        'antibioticClassUsed': input("Antibiotic Class Used (e.g., Tetracyclines, Sulfonamides): "),
        'resistancePattern': input("Resistance Pattern (E.coli / Staphylococcus / Multiple / Streptococcus): ")
    }

    model = joblib.load('amr_risk_model.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    training_columns = joblib.load('training_columns.pkl')

    input_df = pd.DataFrame([user_input])
    input_df_encoded = pd.get_dummies(input_df, columns=categorical_cols)

    for col in training_columns:
        if col not in input_df_encoded.columns:
            input_df_encoded[col] = 0

    input_df_encoded = input_df_encoded[training_columns]

    predicted_class_index = model.predict(input_df_encoded)[0]
    predicted_amrRiskLevel = label_encoder.inverse_transform([predicted_class_index])[0]

    print(f"\nPredicted AMR Risk Level: {predicted_amrRiskLevel}")


predict_amr_risk()