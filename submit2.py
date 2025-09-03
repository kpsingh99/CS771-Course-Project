import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Function to map the 8-bit challenge into a higher-dimensional feature space
def my_map(X):
    """
    This function takes the 8-bit challenge and maps it to a higher-dimensional feature space.
    We will expand the challenge using a simple polynomial feature mapping (XOR features).
    """
    num_bits = X.shape[1]
    feat = np.zeros((X.shape[0], num_bits * (num_bits + 1) // 2))  # Pairwise interactions

    # Creating pairwise feature vectors for each challenge (binary combinations)
    idx = 0
    for i in range(num_bits):
        for j in range(i, num_bits):
            feat[:, idx] = X[:, i] * X[:, j]  # Interaction term between bits i and j
            idx += 1
    return feat

# Function to train a linear model using the provided training data
def my_fit(X_train, y_train):
    """
    This function learns a linear model using the training data.
    We use LogisticRegression to train the model on the mapped features.
    """
    Xf = my_map(X_train)
    model = LogisticRegression(max_iter=10000,  penalty="l2", C=1.0, tol=1e-5)
    model.fit(Xf, y_train)
    w = model.coef_.flatten()
    b = model.intercept_[0]
    return w, b

# Function to evaluate the model on the test data
def my_decode(model, X_test, y_test):
    """
    This function decodes the model and evaluates its accuracy on the test data.
    """
    # Map the test challenges to the same feature space as the training data
    X_test_mapped = my_map(X_test)

    # Predict the response using the learned model
    y_pred = model.predict(X_test_mapped)

    # Calculate the accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")

# Example: Loading the training and test data
def load_data():
    # Load the training and test data from the provided files
    train_data = np.loadtxt('/content/public_trn.txt', dtype=int)
    test_data = np.loadtxt('/content/public_tst.txt', dtype=int)

    X_train = train_data[:, :-1]  # The first 8 columns are the challenge bits
    y_train = train_data[:, -1]   # The last column is the response (1-bit)

    X_test = test_data[:, :-1]    # The first 8 columns are the challenge bits
    y_test = test_data[:, -1]     # The last column is the response (1-bit)

    return X_train, y_train, X_test, y_test

# Main function to execute the solution
def main():
    # Load the training and test data
    X_train, y_train, X_test, y_test = load_data()

    # Train the model on the training data
    model = my_fit(X_train, y_train)

    # Evaluate the model on the test data
    my_decode(model, X_test, y_test)

