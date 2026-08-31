# 📊 Customer Churn Prediction

An end-to-end Machine Learning application that predicts whether a customer is likely to churn based on their demographic, service, contract, and billing information.

The project uses **Gradient Boosting Classifier** and provides an interactive **Streamlit** web application with prediction probability, analytics, visualizations, customer insights, and downloadable PDF reports.

---

## 🚀 Live Demo

🔗 **Streamlit App:**  
https://customer-churn-prediction-vhpurrleef79hvtdvx2wun.streamlit.app/

## 📌 Project Overview

Customer churn is an important business problem for subscription-based companies.

The goal of this project is to:

- Predict whether a customer will churn
- Display the probability of churn
- Analyze important customer characteristics
- Provide visual analytics
- Generate useful customer insights
- Provide a downloadable PDF report

---

## 🎯 Problem Statement

The objective is to build a Machine Learning model that can classify customers into:

- **Churn = Yes**
- **Churn = No**

The model learns patterns from customer demographic information, service usage, contract details, and billing information.

---

## 📂 Dataset

The project uses the **Telco Customer Churn dataset**.

### Dataset Shape

- **Rows:** 7,043
- **Columns:** 21

### Important Features

- Customer ID
- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Multiple Lines
- Internet Service
- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming TV
- Streaming Movies
- Contract
- Paperless Billing
- Payment Method
- Monthly Charges
- Total Charges

### Target Variable

`Churn`

- `Yes` → Customer churned
- `No` → Customer retained

---

## 🔍 Exploratory Data Analysis

The dataset was analyzed to understand:

- Dataset structure
- Data types
- Missing values
- Duplicate records
- Numerical features
- Categorical features
- Customer churn patterns
- Billing and tenure relationships

### Initial Data Checks

- Dataset contains **7,043 records**
- Dataset contains **21 columns**
- Duplicate rows: **0**
- `TotalCharges` required numeric conversion because it was initially stored as an object.

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

### 1. Customer ID Removal

`customerID` was removed because it is an identifier and does not provide meaningful predictive information.

### 2. Target Encoding

The target variable was converted:
Yes → 1
No  → 0
How Prediction Works

The user enters customer information through the Streamlit interface.

The application then:

User Input
    ↓
DataFrame Creation
    ↓
Missing Value Handling
    ↓
Categorical Encoding
    ↓
Gradient Boosting Model
    ↓
Churn Prediction
    ↓
Churn Probability
    ↓
Customer Insights

The application displays:

Churn prediction
Churn probability
Customer information
Analytics
Visualizations

**Streamlit Application**

The project includes an interactive Streamlit dashboard.

Main Features

🏠 Customer input interface

🤖 Machine Learning prediction

📊 Prediction probability

📈 Interactive analytics

📉 Churn visualizations

💡 Customer insights

📄 Downloadable PDF report

🎯 Easy-to-use dashboard

**Analytics**

The application provides visual analytics to help understand customer churn.

Examples include:

Churn distribution
Tenure analysis
Monthly charges analysis
Customer segment analysis
Prediction probability
Model performance

These visualizations make the Machine Learning results easier to understand.

**📄 PDF Report**

The application provides a downloadable PDF report containing:

Customer details
Churn prediction
Prediction probability
Analytics
Graphs
Customer insights
Suggestions
```text
Yes → 1
No  → 0
