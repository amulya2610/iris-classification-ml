import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

print("shape:", X.shape)
print("classes:", np.unique(y))

print("head:
", X.head())

df = pd.concat([X, y.rename("target")], axis=1)
sns.pairplot(df, hue="target")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(X.corr(), annot=True)
plt.title("corr")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train_s)
plt.figure(figsize=(6,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y_train, edgecolor='k')
plt.xlabel("pc1")
plt.ylabel("pc2")
plt.title("pca")
plt.show()

models = {
    "logreg": LogisticRegression(max_iter=200),
    "tree": DecisionTreeClassifier(random_state=42),
    "rf": RandomForestClassifier(random_state=42),
    "svm": SVC()
}

for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    print(f"
{name}")
    print("acc:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.title(f"cm - {name}")
    plt.ylabel("true")
    plt.xlabel("pred")
    plt.show()
