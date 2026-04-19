# House Price Prediction Using Linear Regression

A machine learning project that predicts residential sale prices using a linear regression baseline and structured housing data. The repository focuses on core data preparation, feature selection, model training, and evaluation in a simple, readable workflow.

## About

This project uses selected numerical housing features to estimate `SalePrice` from the Ames housing dataset. It is designed as a practical introduction to supervised learning with regression and demonstrates a simple baseline approach before moving to more advanced models.

## Features Used

- `GrLivArea`
- `BedroomAbvGr`
- `FullBath`

## Tech Stack

- Python
- Pandas
- Scikit-learn

## Model Performance

- RMSE: approximately 52,976
- R^2 Score: approximately 0.634

## Repository Contents

- `house_price_prediction.py` - training and evaluation script
- `train.csv` - input dataset file
- `README.md` - project overview and usage notes

## How To Run

```bash
pip install pandas scikit-learn
python house_price_prediction.py
```

## Learning Focus

This project demonstrates:

- basic regression modeling
- feature-based price prediction
- model evaluation with RMSE and R^2
- practical use of Python for applied machine learning

## Future Improvements

- add data visualization and feature correlation analysis
- compare linear regression with tree-based models
- add train/test configuration and reproducibility controls
- package the workflow into a notebook or small web app
