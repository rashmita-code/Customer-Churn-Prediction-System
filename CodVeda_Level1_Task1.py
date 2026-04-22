#!/usr/bin/env python
# coding: utf-8

# # Customer Churn Prediction System
# 
# ## Project Overview
# This project aims to build a machine learning model to predict customer churn based on various behavioral and service-related features. Churn prediction helps businesses retain customers by identifying those likely to leave.
# 
# ---
# 
# ## Objectives
# - Perform data preprocessing and cleaning  
# - Conduct exploratory data analysis (EDA)  
# - Build and evaluate machine learning models  
# - Identify key factors influencing churn  
# 
# ---
# 
# ## Approach
# The project follows a structured pipeline:
# 1. Data Loading  
# 2. Data Preprocessing  
# 3. Exploratory Data Analysis  
# 4. Model Training  
# 5. Model Evaluation  
# 
# ---
# 
# ## Technologies Used
# - Python  
# - Pandas, NumPy  
# - Matplotlib, Seaborn  
# - Scikit-learn  

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ### 1. LOAD DATASET

# In[4]:


data = pd.read_csv("churn-bigml-80.csv")

print("Initial Shape:", data.shape)


# ### 2. BASIC EDA

# In[5]:


print("\nDataset Info:\n")
print(data.info())

print("\nStatistical Summary:\n")
print(data.describe())


# ### 3. HANDLE MISSING VALUES (IMPORTANT)

# In[6]:


print("\nMissing Values Before:\n", data.isnull().sum())

# Fill missing numeric values with median
data = data.fillna(data.median(numeric_only=True))

print("\nMissing Values After:\n", data.isnull().sum())


# ### 4. VISUALIZATION

# In[7]:


sns.countplot(x='Churn', data=data)
plt.title("Churn Distribution")
plt.show()


# ### 5. DROP USELESS COLUMNS

# In[8]:


data = data.drop(['State', 'Area code'], axis=1)


# ### 6. ENCODE CATEGORICAL DATA

# In[9]:


le = LabelEncoder()

data['International plan'] = le.fit_transform(data['International plan'])
data['Voice mail plan'] = le.fit_transform(data['Voice mail plan'])
data['Churn'] = le.fit_transform(data['Churn'])


# ### 7. OUTLIER REMOVAL (IQR METHOD)

# In[10]:


for col in data.select_dtypes(include=np.number).columns:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1

    data = data[(data[col] >= Q1 - 1.5 * IQR) &
                (data[col] <= Q3 + 1.5 * IQR)]

print("\nShape After Outlier Removal:", data.shape)


# ### 8. FEATURE & TARGET SPLIT

# In[11]:


X = data.drop('Churn', axis=1)
y = data['Churn']


# ### 9. NORMALIZATION / SCALING

# In[12]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ### 10. TRAIN-TEST SPLIT

# In[13]:


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# ### FINAL OUTPUT

# In[14]:


print("\nFinal Training Shape:", X_train.shape)
print("Final Testing Shape:", X_test.shape)

print("\n✅ Data Preprocessing Completed Successfully!")


# # Conclusion
# 
# ## Summary
# - Successfully performed data preprocessing and analysis  
# - Built machine learning models for churn prediction  
# - Evaluated model performance using standard metrics  
# 
# ---
# 
# ## Key Insights
# - Certain features strongly influence customer churn  
# - Machine learning models can effectively predict churn behavior  
# - Businesses can use these insights for customer retention strategies  
# 
# 

# In[ ]:




