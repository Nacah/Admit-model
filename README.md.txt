# University Admission Chance Predictor

This project is a **machine learning model** that predicts the probability of a student being accepted into a university based on **7 input parameters**.

## Project Description

The model takes 7 key features of a student and outputs the likelihood (chance) of admission. It is designed to help students estimate their chances before applying.  

The project includes:
- **Data preprocessing**: cleaning and preparing the dataset.
- **Exploratory Data Analysis (EDA)**: to visualize feature correlations and distributions.
- **Model training**: currently using a **linear regression model**.
- **Prediction**: the trained model can predict a student's probability of being admitted.

## Features Used

1. GRE Score  
2. TOEFL Score  
3. University Rating  
4. Statement of Purpose (SOP) Strength  
5. Letter of Recommendation (LOR) Strength  
6. Undergraduate GPA (CGPA)  
7. Research Experience  

## How the Code Works

1. **Load Data**: Load the dataset (CSV or other format).  
2. **EDA**: Analyze data distributions, feature correlations, and visualize key patterns.  
3. **Preprocessing**: Scale or normalize features if needed.  
4. **Train Model**: Fit a linear regression model on the data.  
5. **Predict**: Use the model to calculate admission probability for new students.  

The code is **fully commented**, so each step can be easily understood and modified.

## Dependencies

The project uses Python with the following main libraries:

- `pandas` — for data handling and manipulation  
- `numpy` — for numerical operations  
- `matplotlib` / `seaborn` — for data visualization  
- `scikit-learn` — for model training and evaluation  

To install dependencies, run:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
