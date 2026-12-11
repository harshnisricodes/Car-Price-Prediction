# 🚗 Used Car Price Prediction | Machine Learning

\<p align="center">   \<strong>An Intelligent Machine Learning Approach to Estimating Used Car Prices\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.x-blue?logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Machine%20Learning-Regression-purple](https://img.shields.io/badge/Machine%20Learning-Regression-purple)" />   \<img src="[https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Status-Completed-success](https://img.shields.io/badge/Status-Completed-success)" /> \</p>

---

## 🌟 Project Overview

Can machine learning estimate the resale value of a used car?

This project explores that question by developing a **Car Price Prediction System** using Python and Machine Learning.

The system analyzes important vehicle characteristics, including showroom price, kilometers driven, fuel type, transmission, previous owners, brand and vehicle age, to estimate the selling price of a used car.

The project covers the complete machine learning workflow, from data exploration and preprocessing to model training, evaluation and prediction.

## 🎯 Key Objectives

- Analyze and understand used car market data.
- Identify factors that influence vehicle resale prices.
- Perform data cleaning and exploratory data analysis.
- Build and compare multiple regression models.
- Develop a reusable model for predicting car prices.

## 🧰 Technology Stack

| Category                | Technologies        |
| ----------------------- | ------------------- |
| Programming             | Python              |
| Data Manipulation       | Pandas, NumPy       |
| Data Visualization      | Matplotlib, Seaborn |
| Machine Learning        | Scikit-learn        |
| Model Persistence       | Joblib              |
| Development Environment | VS Code             |

## 📂 Dataset Overview

The project uses a used car dataset containing vehicle specifications and their selling prices.

| Dataset Information       | Details       |
| ------------------------- | ------------- |
| Original Records          | 301           |
| Records After Cleaning    | 299           |
| Input Features            | 8             |
| Missing Values            | 0             |
| Duplicate Records Removed | 2             |
| Prediction Target         | Selling Price |

**Important Features:**

- Present Price
- Kilometers Driven
- Fuel Type
- Selling Type
- Transmission
- Previous Owners
- Car Brand
- Car Age

## 🔍 Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand patterns and relationships within the dataset.

**Visualizations included:**

1. Selling Price Distribution
2. Kilometers Driven vs Selling Price
3. Brand-wise Average Selling Price
4. Manufacturing Year vs Selling Price
5. Actual vs Predicted Selling Price

## 🤖 Machine Learning Approach

Three regression algorithms were implemented and evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Workflow:**

```text
Dataset Collection
       ↓
Data Cleaning
       ↓
Exploratory Data Analysis
       ↓
Feature Engineering
       ↓
Data Preprocessing
       ↓
Train-Test Split (80:20)
       ↓
Model Training
       ↓
Model Evaluation
       ↓
Best Model Selection
       ↓
Car Price Prediction
```

## 📊 Model Performance & Evaluation

The models were evaluated using MAE, MSE, RMSE and R² Score.

| Algorithm         |       MAE |      RMSE |  R² Score |
| ----------------- | --------: | --------: | --------: |
| Linear Regression |     1.349 | **2.391** | **0.778** |
| Decision Tree     | **1.314** |     2.974 |     0.657 |
| Random Forest     |     1.356 |     3.313 |     0.574 |

### 🏆 Best Performing Model: Linear Regression

- R² Score: 0.778
- RMSE: 2.391
- MAE: 1.349

Linear Regression achieved the best overall result on the held-out test dataset, with the lowest RMSE and highest R² score among the three evaluated models.

*Note: Model performance is based on one train-test split and may vary with different data splits.*

## ⚙️ Project Structure

```text
Car_Price_Prediction/
│
├── dataset/
│   └── car data.csv
│
├── screenshots/
│   ├── price_distribution.png
│   ├── mileage_vs_price.png
│   ├── brand_analysis.png
│   ├── year_vs_price.png
│   └── actual_vs_predicted.png
│
├── models/
│   └── car_price_model.pkl
│
├── car_price_prediction.py
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

Follow these steps to run the project locally.

**1. Clone the repository**

```bash
git clone https://github.com/harshnisricodes/Car_Price_Prediction.git
```

**2. Navigate to the project directory**

```bash
cd Car_Price_Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Execute the program**

```bash
py car_price_prediction.py
```

**5. Enter the vehicle details**

Provide the requested vehicle information to receive an estimated selling price.

## 💡 Key Learning Outcomes

Through this project, I gained practical experience in:

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Feature engineering
- Categorical data encoding
- Regression algorithms
- Model performance evaluation
- Model saving and loading using Joblib
- Building an end-to-end machine learning workflow

## 🔮 Future Enhancements

- Develop an interactive web application using Flask.
- Improve prediction performance through hyperparameter tuning and cross-validation.
- Explore additional regression algorithms.
- Add more vehicle specifications and a larger dataset.
- Build a user-friendly dashboard for car price estimation.

## 👩‍💻 Developer

**Harshni Sri**

Computer Science and Engineering Student

Interested in Artificial Intelligence, Machine Learning and Full Stack Development.

\<p>
&#x20; \<a href="[https://github.com/harshnisricodes](https://github.com/harshnisricodes)">
&#x20;   \<img src="[https://img.shields.io/badge/GitHub-harshnisricodes-black?logo=github](https://img.shields.io/badge/GitHub-harshnisricodes-black?logo=github)" />
&#x20; \</a>
\</p>

---

\<p align="center">
&#x20; \<strong>Built with Python, Machine Learning and a passion for solving real-world problems. 🚀\</strong>
\</p>
