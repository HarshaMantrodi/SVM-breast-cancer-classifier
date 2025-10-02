# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the dataset
try:
    data = pd.read_csv('breast-cancer.csv')
except FileNotFoundError:
    print("Error: 'breast-cancer.csv' not found. Make sure the file is in the correct directory.")
    exit()


# 2. Prepare the data
# Drop the 'id' column as it is not needed for prediction
data = data.drop('id', axis=1)

# Encode the 'diagnosis' column (M=1, B=0)
label_encoder = LabelEncoder()
data['diagnosis'] = label_encoder.fit_transform(data['diagnosis'])

# Separate features (X) and target (y)
X = data.drop('diagnosis', axis=1)
y = data['diagnosis']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 3. Train an SVM with a linear kernel
print("--- Training Linear SVM ---")
linear_svm = SVC(kernel='linear', random_state=42)
linear_svm.fit(X_train_scaled, y_train)

# Make predictions and evaluate
y_pred_linear = linear_svm.predict(X_test_scaled)
accuracy_linear = accuracy_score(y_test, y_pred_linear)
print(f"Linear SVM Accuracy: {accuracy_linear:.4f}")
print("Classification Report:\n", classification_report(y_test, y_pred_linear))
print("-" * 30)


# 4. Train an SVM with an RBF kernel
print("\n--- Training RBF SVM ---")
rbf_svm = SVC(kernel='rbf', random_state=42)
rbf_svm.fit(X_train_scaled, y_train)

# Make predictions and evaluate
y_pred_rbf = rbf_svm.predict(X_test_scaled)
accuracy_rbf = accuracy_score(y_test, y_pred_rbf)
print(f"RBF SVM Accuracy: {accuracy_rbf:.4f}")
print("Classification Report:\n", classification_report(y_test, y_pred_rbf))
print("-" * 30)


# 5. Tune hyperparameters (C and gamma) for the RBF SVM using GridSearchCV
print("\n--- Hyperparameter Tuning for RBF SVM ---")
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf']
}

# Use GridSearchCV for cross-validation
grid = GridSearchCV(SVC(random_state=42), param_grid, refit=True, verbose=0, cv=5) # Reduced verbosity
grid.fit(X_train_scaled, y_train)

# Print the best parameters found
print("\nBest Parameters found by GridSearchCV:")
print(grid.best_params_)

# Evaluate the best model
grid_predictions = grid.predict(X_test_scaled)
accuracy_grid = accuracy_score(y_test, grid_predictions)
print(f"\nTuned RBF SVM Accuracy: {accuracy_grid:.4f}")
print("Classification Report for Tuned Model:\n", classification_report(y_test, grid_predictions))
print("-" * 30)


# 6. Visualize the decision boundary using the first two features for simplicity
# This is a 2D representation of a multi-dimensional decision boundary
print("\n--- Generating Decision Boundary Plots ---")

# -- Prepare data for 2D visualization --
# Select only the first two features from the original dataset
X_2d = X.iloc[:, :2]

# Create a NEW scaler that will be fit ONLY on the 2D data
scaler_2d = StandardScaler()
X_scaled_2d = scaler_2d.fit_transform(X_2d)

# -- Re-train models on the 2D data --
# Train a linear SVM on the 2D data
linear_svm_2d = SVC(kernel='linear', random_state=42)
linear_svm_2d.fit(X_scaled_2d, y)

# Train a tuned RBF SVM on the 2D data using the best parameters from the full model
best_params = grid.best_params_
rbf_svm_2d_tuned = SVC(kernel='rbf', C=best_params['C'], gamma=best_params['gamma'], random_state=42)
rbf_svm_2d_tuned.fit(X_scaled_2d, y)

# -- Define the plotting function --
def plot_decision_boundary(X_plot, y_plot, model, title):
    """
    Plots the decision boundary for a given model on 2D scaled data.
    """
    h = .02  # step size in the mesh

    # Create a mesh to plot in
    x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
    y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Make predictions on every point in the mesh
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot the decision boundary and the data points
    plt.figure() # Create a new figure for each plot
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.8)
    plt.scatter(X_plot[:, 0], X_plot[:, 1], c=y_plot, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.xlabel(f'{X.columns[0]} (scaled)')
    plt.ylabel(f'{X.columns[1]} (scaled)')
    plt.title(title)
    plt.show()

# -- Generate and show the plots --
plot_decision_boundary(X_scaled_2d, y, linear_svm_2d, 'Linear SVM Decision Boundary (2D)')
plot_decision_boundary(X_scaled_2d, y, rbf_svm_2d_tuned, 'Tuned RBF SVM Decision Boundary (2D)')
print("Plots displayed successfully.")