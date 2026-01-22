import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

def create_output_dir(path="outputs"):
    """
    Create output directory if it does not exist
    """
    os.makedirs(path, exist_ok=True)

def save_metrics(accuracy, precision, recall, TN, FP, FN, TP, path="outputs"):
    """
    Save evaluation metrics to a text file
    """
    create_output_dir(path)

    with open(f"{path}/metrics.txt", "w") as f:
        f.write("Model Evaluation Metrics\n")
        f.write("------------------------\n")
        f.write(f"Accuracy  : {accuracy*100:.2f}%\n")
        f.write(f"Precision : {precision*100:.2f}%\n")
        f.write(f"Recall    : {recall*100:.2f}%\n\n")
        f.write("Confusion Matrix Values\n")
        f.write(f"TN: {TN}, FP: {FP}, FN: {FN}, TP: {TP}\n")

def save_confusion_matrix(cm, path="outputs"):
    """
    Save confusion matrix as CSV
    """
    create_output_dir(path)

    cm_df = pd.DataFrame(
        cm,
        columns=["Predicted No Disease", "Predicted Disease"],
        index=["Actual No Disease", "Actual Disease"]
    )

    cm_df.to_csv(f"{path}/confusion_matrix.csv")

def save_summary(accuracy, precision, recall, TN, FP, FN, TP, path="outputs"):
    """
    Save all metrics in a single CSV file
    """
    create_output_dir(path)

    summary = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP
    }

    pd.DataFrame([summary]).to_csv(f"{path}/summary.csv", index=False)


def load_data(path):
    """
    Load dataset from given path
    """
    df = pd.read_csv(path)
    return df


def split_data(df, target_column="target", test_size=0.2, random_state=42):
    """
    Split data into train and test sets
    """
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression model
    """
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def make_predictions(model, X_test):
    """
    Generate predictions on test data
    """
    return model.predict(X_test)


def evaluate_model(y_test, y_pred):
    """
    Calculate evaluation metrics
    """
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    return accuracy, precision, recall


def get_confusion_matrix(y_test, y_pred):
    """
    Generate confusion matrix and extract TP, TN, FP, FN
    """
    cm = confusion_matrix(y_test, y_pred)
    TN, FP, FN, TP = cm.ravel()

    return cm, TN, FP, FN, TP
