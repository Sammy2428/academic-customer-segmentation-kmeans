# Customer Segmentation and Profiling using K-Means Clustering

Course-Based Project for **Artificial Intelligence and Intelligent Systems Laboratory (25PC2AS01)** — M.Tech (AI & DS), VNR VJIET.

## Overview
This project segments 200 retail customers from the **Mall Customers** dataset into five actionable buyer profiles using **K-Means Clustering** (`k-means++` initialization) and determines the optimal number of clusters ($K = 5$) via the **Elbow Method (WCSS)**.

## Customer Segments Identified
1. **Standard Customers:** Average Annual Income, Average Spending Score
2. **Target / VIP Customers:** High Annual Income, High Spending Score
3. **Impulsive Buyers:** Low Annual Income, High Spending Score
4. **Careful Spenders:** High Annual Income, Low Spending Score
5. **Sensible / Budget Shoppers:** Low Annual Income, Low Spending Score

## How to Run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python customer_segmentation.py