<<<<<<< HEAD
# 🚦 Traffic Accident Risk Prediction System

An AI-powered machine learning application that predicts the **risk level of a traffic accident** based on weather, road, traffic, and environmental conditions.

The project combines multiple transportation datasets, performs feature engineering, trains several machine learning models, and deploys the best-performing model using Streamlit.

---

## 📌 Features

- Predicts **Low**, **Medium**, or **High** accident risk
- Interactive Streamlit web application
- Automatic feature engineering
- Weather normalization
- Unit conversion
- Multiple ML model comparison
- Risk probability visualization
- Risk factor explanation
- Best model saved automatically

---

## 🛠 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- KaggleHub

---

## 📂 Datasets Used

### 1. US Accidents Dataset
Used for:
- Temperature
- Weather
- Visibility
- Date & Time

### 2. Metro Interstate Traffic Volume Dataset
Used for:
- Traffic-related information

### 3. Synthetic Transportation Dataset
Used for:
- Road Condition
- Traffic Density

---

## 📊 Features Used

The model uses the following features:

- Temperature
- Weather
- Visibility
- Road Condition
- Traffic Density
- Month
- Day
- Hour
- Day of Week
- Weekend
- Rush Hour

---

## 🤖 Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

### Best Model

🏆 **Random Forest Classifier**

---

## 📁 Project Structure

```
Accident_Prediction/
│
├── data/
│   ├── final_dataset.csv
│   ├── final_dataset_cleaned.csv
│   ├── metro.csv
│   ├── synthetic.csv
│   └── us_accidents.csv
│
├── models/
│   ├── best_model.pkl
│   ├── weather_encoder.pkl
│   ├── road_encoder.pkl
│   ├── traffic_encoder.pkl
│   ├── target_encoder.pkl
│   └── results.csv
│
├── outputs/
│   ├── decision_tree_cm.png
│   ├── feature_importance.png
│   ├── knn_cm.png
│   ├── logistic_regression_cm.png
│   ├── random_forest_cm.png
│   ├── roc_curve.png
│   ├── svm_cm.png
│   └── model_comparison.csv
│
├── app.py
├── dataset.py
├── preprocessing.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Move into the project directory:

```bash
cd YOUR_REPOSITORY
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

Launch the Streamlit app:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🔄 Project Workflow

```
Datasets
      │
      ▼
dataset.py
      │
      ▼
preprocessing.py
      │
      ▼
Feature Engineering
      │
      ▼
Risk Score Generation
      │
      ▼
Risk Level Classification
      │
      ▼
train.py
      │
      ▼
Model Comparison
      │
      ▼
Best Model Saved
      │
      ▼
Streamlit App
```

---

## 📈 Model Evaluation

The project compares multiple machine learning algorithms using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

The best-performing model is automatically saved and used for prediction.

---

## 🌐 Streamlit Interface

The web application allows users to enter:

- Temperature
- Weather
- Visibility
- Road Condition
- Traffic Density
- Month
- Day
- Hour

The application predicts:

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

It also displays:

- Prediction confidence
- Probability of each risk level
- Detected risk factors

---

## 👩‍💻 Author

**Pritika Siyan**

B.Tech Student

Machine Learning Project

---

## 📜 License

This project is developed for educational purposes.
=======
# Road_Accident_Prediction
>>>>>>> 378c4c6c332b63c06f804aa4ea971a33aa862a55
