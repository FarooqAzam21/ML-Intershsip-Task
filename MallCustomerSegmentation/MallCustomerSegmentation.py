import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

df = pd.read_csv((r'C:\Users\Farooq\Desktop\New folder (4)\InternshipTask\MallCustomerSegmentation\Mall_Customers.csv'))
print(df.head())
X = df[['Annual Income (k$)' , 'Spending Score (1-100)']]
scaler = StandardScaler()
X_Scaled = scaler.fit_transform(X)
wcss=[]
for k in range (1,11):
    kmeans = KMeans(n_clusters=k , random_state=42 , n_init=10)
    kmeans.fit(X_Scaled)
    wcss.append(kmeans.inertia_)
plt.plot(range(1,11) , wcss , marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("wcss")
plt.title("Elbow Method for optimal k")
plt.show() 
kmeans = KMeans(n_clusters=5 , random_state=42 , n_init=10)
df['Cluster'] = kmeans.fit_predict(X_Scaled)
plt.figure(figsize=(8,6))
sns.scatterplot(x="Annual Income (k$)" , y ="Spending Score (1-100)" , hue = "Cluster" , data = df , palette='Set1', s=100 )
plt.title("Customer Segmentation using KMeans")
plt.show()    