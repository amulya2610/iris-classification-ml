# Iris Classification using Machine Learning

This project applies multiple machine learning algorithms to classify Iris flower species based on sepal and petal measurements. It demonstrates the end-to-end ML workflow: data exploration, preprocessing, dimensionality reduction, model training, and evaluation.

## Dataset
The famous Iris dataset from scikit-learn, containing 150 samples across 3 classes:
- Setosa
- Versicolor
- Virginica

## Workflow
1. Data exploration (pairplots, correlations)
2. Train-test split with standardization
3. PCA for dimensionality reduction & visualization
4. Model training:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Support Vector Machine
5. Evaluation with accuracy, classification report, and confusion matrices

## Results
- All models achieved >95% accuracy on the test set
- Random Forest and SVM performed the best
- Visualizations show clear class separations in feature space

## Relevance
Although demonstrated on the Iris dataset, this workflow is directly transferable to real-world business domains such as **talent analytics**, where classification models can predict:
- Employee attrition
- Candidate-job fit
- Hiring cycle durations

## Requirements
Install dependencies with:
