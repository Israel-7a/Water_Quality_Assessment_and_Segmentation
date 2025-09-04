Water Quality Assessment and Segmentation

This project explores water potability prediction and quality segmentation using machine learning techniques. The dataset comes from Kaggle’s Water Potability dataset
, which contains water quality metrics such as pH, hardness, solids, sulfate, conductivity, and others.

Objectives

Predict whether water is potable (drinkable) or not.

Explore clustering methods to group water samples with similar characteristics.

Practice a full machine learning pipeline: preprocessing, balancing, classification, hyperparameter tuning, and unsupervised learning.

Methods
Data Preparation

Handled missing values using median imputation.

Standardized features to improve model performance.

Balanced the dataset using SMOTE (oversampling technique).

Models

Logistic Regression (baseline).

Random Forest (tuned with GridSearchCV).

Evaluated models with classification reports, confusion matrices, and ROC curves.

Clustering

Applied K-means clustering.

Used Elbow method and Silhouette score to assess cluster quality.

Visualized clusters using PCA projection.

Results

Logistic Regression performed poorly on the minority class.

Random Forest performed better, with ~65% accuracy and improved balance across classes.

Clustering results were weak (Silhouette score ~0.07), highlighting limitations of this dataset.

Key Learnings

Data quality matters: noisy/unbalanced datasets can make clustering difficult.

A complete pipeline (imputation → scaling → balancing → classification → tuning → clustering) is still valuable and reusable on better datasets.

Demonstrates multiple skills: supervised learning, hyperparameter tuning, and unsupervised segmentation.

Limitations

The dataset has significant class imbalance and overlapping feature distributions, which limited model performance.

Clustering did not reveal strong natural groupings.




How to Use
# Clone repository
git clone https://github.com/Israel-7a/Water_Quality_Assessment_and_Segmentation.git
cd Water_Quality_Assessment_and_Segmentation

# Install dependencies
pip install -r requirements.txt

# Run pipeline
python Water_Quality_Assessment_and_Segmentation.py

Dataset Reference

Kaggle – Water Potability Dataset

