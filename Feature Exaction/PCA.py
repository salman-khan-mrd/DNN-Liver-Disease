# Step 1: Install necessary libraries (if not already installed)
!pip install -q scikit-learn matplotlib

# Step 2: Import required packages
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 3: Load example dataset (replace with your own)
from google.colab import files
uploaded = files.upload()
import pandas as pd
import io
df2 =  pd.read_csv(list(uploaded.keys())[0])
X = df2.iloc[:, :-1].values
y = df2.iloc[:, -1].values


# Step 4: Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: Apply PCA and visualize explained variance
pca = PCA().fit(X_scaled)
plt.figure(figsize=(10,6))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.xlabel('Number of PCA Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Explained Variance vs. Number of Components')
plt.grid(True)
plt.show()

# Step 6: Choose number of components (e.g., 10)
n_components = 10
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

# Step 7: Train/test split and model training
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Step 8: Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy with {n_components} PCA components: {accuracy:.4f}")



