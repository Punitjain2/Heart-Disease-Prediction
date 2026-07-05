# Heart Disease Prediction

Machine learning project to predict heart disease using patient health metrics. Built with scikit-learn and a Streamlit web app for interactive predictions.

## Dataset

The project uses the [Heart Disease UCI dataset](https://www.kaggle.com/datasets/ronitf/heart-disease-uci) with **1,025 records** and **13 features**:

| Feature | Description |
|---------|-------------|
| age | Age in years |
| sex | Sex (0 = female, 1 = male) |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression induced by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels (0–3) |
| thal | Thalassemia type |

**Target:** `0` = no disease, `1` = disease present

## Model Performance

| Model | Test Accuracy |
|-------|---------------|
| Logistic Regression | ~81% |
| Random Forest | ~100% |

The deployed model uses **Random Forest** with **8 selected features**: `sex`, `cp`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.

## Project Structure

```
Heart-Disease-Prediction/
├── dataset/
│   └── heart.csv          # Dataset
├── models/
│   └── heart_model.joblib # Trained model (generated)
├── heart_disease.ipynb    # EDA & model comparison notebook
├── train_model.py         # Train and save model
├── app.py                 # Streamlit prediction app
├── requirements.txt
└── README.md
```

## Setup

```bash
# Clone the repository
git clone https://github.com/Punitjain2/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction

# Create virtual environment (optional)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py
```

## Usage

### Jupyter Notebook

Open `heart_disease.ipynb` for exploratory data analysis, feature selection, and model comparison.

### Streamlit App

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`) and enter patient details to get a prediction.

## Tech Stack

- Python 3
- pandas, NumPy, Matplotlib
- scikit-learn (Logistic Regression, Random Forest, SelectKBest)
- Streamlit
- Jupyter Notebook

## Author

**Punit Jain**

## License

This project is open source and available for educational purposes.
