#!/usr/bin/env python
# coding: utf-8

# # Water Quality Analysis & Potability Prediction
# 
# Quick workflow for EDA, SMOTE, and classification models. Add your own notes/observations after each step.

# In[1]:


#importing all relevant libraries 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay

from imblearn.over_sampling import SMOTE

# basic plot settings
plt.rcParams.update({'figure.figsize': (7,5)})


# In[2]:


# load data
df = pd.read_csv("water_potability.csv")
df.head()


# In[3]:


# quick checks
print("Shape:", df.shape)
print("Missing:", df.isna().sum().sum())
print("Potability counts:\n", df['Potability'].value_counts())


# In[4]:


# features/target
X = df.drop("Potability", axis=1)
y = df["Potability"]

# impute missing with median
X = SimpleImputer(strategy="median").fit_transform(X)

# scale features
X = StandardScaler().fit_transform(X)


# In[5]:


# split before SMOTE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# apply SMOTE only on train
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("Before:", y_train.value_counts().to_dict())
print("After:", pd.Series(y_train_res).value_counts().to_dict())


# In[6]:


# logistic regression baseline
log_reg = LogisticRegression(class_weight="balanced", max_iter=1000)
log_reg.fit(X_train_res, y_train_res)

# random forest baseline
rf = RandomForestClassifier(random_state=42, n_estimators=200)
rf.fit(X_train_res, y_train_res)

# test preds
for name, model in [("LogReg", log_reg), ("RF", rf)]:
    preds = model.predict(X_test)
    print(f"\n{name} report:")
    print(classification_report(y_test, preds))


# In[7]:


# rf tuning (smaller grid to save time)
params = {"n_estimators":[100,200], "max_depth":[None,10,20]}

gs = GridSearchCV(RandomForestClassifier(random_state=42), param_grid=params, cv=3, scoring="f1", n_jobs=-1)
gs.fit(X_train_res, y_train_res)

best_rf = gs.best_estimator_
print("Best RF params:", gs.best_params_)


# In[8]:


# final eval
rf_preds = best_rf.predict(X_test)
print(classification_report(y_test, rf_preds))

# confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, rf_preds)
plt.title("RF Confusion Matrix")
plt.show()

# roc curve
y_prob = best_rf.predict_proba(X_test)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, y_prob):.2f}")
plt.plot([0,1],[0,1],"--")
plt.legend()
plt.title("ROC Curve")
plt.show()


# In[9]:


# feature importance
imp = best_rf.feature_importances_
plt.barh(range(len(imp)), imp)
plt.yticks(range(len(imp)), df.drop("Potability", axis=1).columns)
plt.title("RF Feature Importance")
plt.show()


# ## Clustering Phase: K-means Analysis
# We'll use K-means to segment water sources by chemical characteristics before classification.

# In[10]:


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Elbow method to find optimal k
sse = []
k_range = range(2, 10)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X) 
    sse.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(k_range, sse, marker='o')
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of clusters")
plt.ylabel("SSE")
plt.show()


# In[11]:


# Fit K-means with chosen k (let's start with k=3 as example)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

# Silhouette score to assess clustering quality
sil_score = silhouette_score(X, clusters)
print("Silhouette Score:", sil_score)


# In[12]:


# Add cluster labels to dataframe for analysis
data_clustered = df.copy()
data_clustered['Cluster'] = clusters

# Quick cluster summary
data_clustered.groupby('Cluster').mean()


# In[13]:


# Optional: visualize clusters with first two principal components
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca_components = pca.fit_transform(X)

plt.figure(figsize=(6,4))
plt.scatter(pca_components[:, 0], pca_components[:, 1], c=clusters, cmap='viridis', alpha=0.5)
plt.title("K-means Clusters (PCA Projection)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()


# ### Observations 
# 

# #Dataset might be too messy for strong clustering.
# #Still, basic prediction works well.

# In[22]:


import pyperclip, nbformat
import os

# Replace with your notebook filename
notebook_filename = "Water_Quality_Assessment_and_Segmentation .ipynb"

# Check if file exists before attempting to open it 
if not os.path.exists(notebook_filename):
    print(f"Error: File '{notebook_filename}' not found.")
    print("Please check the filename and make sure it's in the current directory.")
    # You could also provide the full path to the file
    # notebook_filename = "/full/path/to/Water_Quality_Assessment_and_Segmentation.ipynb"
else:
    # Load notebook
    with open(notebook_filename, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Collect all code cells
    all_code = ""
    for cell in nb.cells:
        if cell.cell_type == "code":
            all_code += cell.source + "\n\n"

    # Copy to clipboard
    pyperclip.copy(all_code)

    print("✅ All code copied to clipboard! Now you can paste it anywhere.")


# In[23]:


get_ipython().system('jupyter nbconvert --to script "Water_Quality_Assessment_and_Segmentation .ipynb" --output full_pipeline_review.py')


# In[ ]:




