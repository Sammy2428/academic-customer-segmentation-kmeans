"""
Customer Segmentation and Profiling using K-Means Clustering
Course: Artificial Intelligence and Intelligent Systems Laboratory (25PC2AS01)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Ensure results directory exists
os.makedirs("results", exist_ok=True)

# 1. Load and Inspect the Dataset
df = pd.read_csv("Mall_Customers.csv")
print("=== 1. DATASET INSPECTION ===")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Records:\n", df.head())
print("\nMissing Values per Column:\n", df.isnull().sum())
print("\nStatistical Summary:\n", df.describe())

# 2. Feature Selection (Annual Income vs Spending Score)
X = df.iloc[:, [3, 4]].values

# 3. Elbow Method to Find Optimal K (K = 1 to 10)
print("\n=== 2. ELBOW METHOD (WCSS) ===")
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
    print(f"K = {k:2d} | WCSS = {kmeans.inertia_:.2f}")

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o", linestyle="--", color="navy")
plt.title("The Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
plt.xticks(range(1, 11))
plt.grid(True)
plt.tight_layout()
plt.savefig("results/elbow_plot.png", dpi=150)
plt.show()

# 4. Train Final K-Means Model with K = 5
kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)
df["Cluster"] = y_kmeans

sil_score = silhouette_score(X, y_kmeans)
print("\n=== 3. FINAL MODEL RESULTS (K = 5) ===")
print(f"Silhouette Score: {sil_score:.4f}")

print("\nCluster Centroids (Annual Income k$, Spending Score):")
for idx, center in enumerate(kmeans.cluster_centers_):
    print(f"Cluster {idx} -> Income: {center[0]:.2f} k$, Spending Score: {center[1]:.2f}")

print("\nCustomers per Cluster:")
print(df["Cluster"].value_counts().sort_index())

# 5. Visualize Customer Segments & Centroids
# Note: With random_state=42 on standard Mall_Customers.csv:
# 0: Standard, 1: Target/VIP, 2: Impulsive, 3: Careful, 4: Sensible/Budget
cluster_names = {
    0: "Standard (Avg Income, Avg Spend)",
    1: "Target / VIP (High Income, High Spend)",
    2: "Impulsive (Low Income, High Spend)",
    3: "Careful (High Income, Low Spend)",
    4: "Sensible / Budget (Low Income, Low Spend)"
}
colors = ["red", "blue", "green", "cyan", "magenta"]

plt.figure(figsize=(10, 6))
for i in range(5):
    plt.scatter(
        X[y_kmeans == i, 0],
        X[y_kmeans == i, 1],
        s=80,
        c=colors[i],
        label=f"Cluster {i + 1}: {cluster_names[i]}"
    )

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=250,
    c="yellow",
    edgecolor="black",
    marker="*",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means Clustering")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/customer_clusters.png", dpi=150)
plt.show()