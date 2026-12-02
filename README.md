# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

    1. Import the required Python libraries.
    2. Load the Salary dataset (Salary.csv).
    3. Display the dataset information and check for missing values.
    4. Select the input feature (Level) and target variable (Salary).
    5. Split the dataset into training and testing sets.
    6. Initialize the Decision Tree Regressor model.
    7. Train the model using the training dataset.
    8. Predict employee salaries using the testing dataset.
    9. Evaluate the model using Mean Squared Error (MSE) and R² Score.
    10. Visualize the actual and predicted salary values.
    11. Display the prediction results.
    
## Program:


Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by: Kishorekumar S
RegisterNumber:  212224040162
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings("ignore")

df = pd.read_csv("Salary.csv")
print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
display(df.head())


print("\nDataset Info:")
df.info()
print("\nMissing Values:")
display(df.isnull().sum())


features = ["Level", "Salary"]
X = df[features]
print("\nFeatures Used:", features)


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


inertia = []
max_k = min(10, len(df) - 1)  # 9 for 10 rows
K_range = range(1, max_k + 1)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(K_range, inertia, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia / SSE")
plt.title("Elbow Method (Salary Dataset)")
plt.grid(True)
plt.show()


sil_scores = []
sil_range = range(2, max_k + 1)

for k in sil_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))

plt.figure(figsize=(6, 4))
plt.plot(sil_range, sil_scores, marker="o", color="orange")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Method (Salary Dataset)")
plt.grid(True)
plt.show()


k_final = 3
kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster_labels
print("\nCluster Counts:")
print(df["Cluster"].value_counts().sort_index())
display(df)


centers_scaled = kmeans.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(centers_original, columns=features)
centers_df["Cluster"] = range(k_final)

print("\nCluster Centers (Original Values):")
display(centers_df.round(2))


plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x="Level",
    y="Salary",
    hue="Cluster",
    palette="tab10",
    s=100
)
plt.scatter(
    centers_df["Level"],
    centers_df["Salary"],
    s=250,
    c="black",
    marker="X",
    label="Centroids"
)
plt.xlabel("Level")
plt.ylabel("Salary")
plt.title(f"K-Means Clustering (k={k_final})")
plt.legend()
plt.grid(True)
plt.show()

```

## Output:
<img width="740" height="553" alt="image" src="https://github.com/user-attachments/assets/75988da3-9376-4ddc-ba1b-deaff05b3cb3" />
<img width="737" height="236" alt="image" src="https://github.com/user-attachments/assets/41fab5ca-0757-4e7d-8a89-207eb5de5ae5" />
<img width="735" height="510" alt="image" src="https://github.com/user-attachments/assets/fb2eed23-dc90-4330-9fce-4f4ceacd86b3" />
<img width="732" height="482" alt="image" src="https://github.com/user-attachments/assets/3ec744b7-5386-4793-b6c1-89df42448f0e" />
<img width="731" height="137" alt="image" src="https://github.com/user-attachments/assets/4c85101d-376a-4ecf-bdc5-16c0790ca34c" />
<img width="733" height="425" alt="image" src="https://github.com/user-attachments/assets/ebd8e07c-249e-4cc2-a90e-66aed6dceb2a" />
<img width="732" height="757" alt="image" src="https://github.com/user-attachments/assets/34ad2823-8a1f-4eb9-8b5f-4b79806f2d68" />


## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.
