# House Price Prediction

A Machine Learning project to predict house prices using the California Housing dataset.

## Workflow

- **Data Analysis** – Explored the dataset, identified missing values, and analyzed feature relationships.
- **Train/Test Split** – Used Stratified Shuffle Split to maintain data distribution.
- **Preprocessing** – Handled missing values using median imputation.
- **Categorical Encoding** – Applied One-Hot Encoding to categorical features.
- **Feature Scaling** – Standardized numerical features using StandardScaler.
- **Pipelines** – Built Scikit-Learn pipelines for preprocessing and training.
- **Model Comparison** – Evaluated Linear Regression, Decision Tree, and Random Forest models.
- **Model Inference** – Saved the trained model and pipeline with Joblib for predictions on new data.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Joblib

## Project Files

- `*.ipynb` – Step-by-step implementation
- `housing.csv` – Dataset
- `pipeline.pkl` – Preprocessing pipeline
- `model.pkl` – Trained model
- `input.csv` – Sample input
- `output.csv` – Prediction output

## Dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/camnugent/california-housing-prices

Or download it using `kagglehub`:

```python
import kagglehub

path = kagglehub.dataset_download("camnugent/california-housing-prices")
print("Dataset Path:", path)
```