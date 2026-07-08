import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay

)
 
# PATHS
 
DATA_DIR = "data"
MODEL_DIR = "models"
INPUT_FILE = os.path.join(DATA_DIR,"final_dataset_cleaned.csv")

os.makedirs(MODEL_DIR,exist_ok=True)

# LOAD DATASET
 
#print("\nLoading Dataset...")
df = pd.read_csv(INPUT_FILE)
#print("Dataset Loaded Successfully!")
#print(df.shape)

# FEATURES & TARGET
 
X = df.drop(columns=["Risk_Level","Risk_Score"])

y = df["Risk_Level"]
print("\nFeatures")
print(X.columns.tolist())
print("\nNumber of Features")
print(len(X.columns))
 
# ENCODE TARGET
 
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)
joblib.dump(target_encoder,os.path.join(MODEL_DIR,"target_encoder.pkl"))

#print("\nTarget Classes")

print(target_encoder.classes_)

# TRAIN TEST SPLIT
 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# print("\nTraining Samples :", X_train.shape)
# print("Testing Samples :", X_test.shape)


# NUMERICAL FEATURES

numerical_features = [
    "Temperature",
    "Visibility",
    "Month",
    "Day",
    "Hour"
]
 
# PREPROCESSOR

preprocessor = ColumnTransformer(
    transformers=[("num",StandardScaler(),numerical_features)], remainder="passthrough"
    )

print("\nPreprocessor Created Successfully!")
 
# MODELS
 
models = {

    "Logistic Regression":LogisticRegression(max_iter=5000,random_state=42),
    "Decision Tree":DecisionTreeClassifier(max_depth=10,random_state=42),
    "Random Forest":RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1),
    "KNN":KNeighborsClassifier(n_neighbors=5),
    "SVM":SVC(kernel="rbf",probability=True,random_state=42)

}
 
# RESULTS
 
results = []
best_model = None
best_accuracy = 0

# TRAIN MODELS
 
for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training {name}...")
    print("=" * 60)

    # Create Pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Training Accuracy
    train_accuracy = pipeline.score(X_train, y_train)

    # Testing Accuracy
    test_accuracy = pipeline.score(X_test, y_test)

    # Metrics
    precision = precision_score(y_test,y_pred,average="macro")
    recall = recall_score(y_test,y_pred,average="macro")
    f1 = f1_score(y_test,y_pred,average="macro")

    print(f"Train Accuracy : {train_accuracy:.4f}")
    print(f"Test Accuracy  : {test_accuracy:.4f}")
    print(f"Precision      : {precision:.4f}")
    print(f"Recall         : {recall:.4f}")
    print(f"F1 Score       : {f1:.4f}")

    results.append({
        "Model": name,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # Save Best Model

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_model = pipeline
        
    # CONFUSION MATRIX
    
    cm = confusion_matrix(y_test,y_pred)
    # disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=target_encoder.classes_)
    # disp.plot(cmap="Blues")
    # plt.title(name)
    # plt.show()
 
# RESULTS TABLE

results_df = pd.DataFrame(results)
results_df.sort_values(
    by="Test Accuracy",
    ascending=False,
    inplace=True
)

print("\n")
print("MODEL COMPARISON")
print(results_df)
results_df.to_csv(os.path.join(MODEL_DIR,"results.csv"),index=False)
 
# SAVE MODEL
 
joblib.dump(best_model,os.path.join(MODEL_DIR,"best_model.pkl"))

print("\nBest Model Saved Successfully!")
print("\n")
print("TRAINING COMPLETED")
