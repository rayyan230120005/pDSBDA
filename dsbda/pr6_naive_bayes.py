import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score


df = pd.read_csv("iris.csv")

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

print("Confusion Matrix:")
print(pd.DataFrame(cm, index=labels, columns=labels))

print("\nClass-wise TP, FP, TN, FN:")
for i, label in enumerate(labels):
    TP = cm[i][i]
    FP = cm[:, i].sum() - TP
    FN = cm[i, :].sum() - TP
    TN = cm.sum() - (TP + FP + FN)

    accuracy = (TP + TN) / cm.sum()
    error_rate = 1 - accuracy
    precision = TP / (TP + FP) if (TP + FP) != 0 else 0
    recall = TP / (TP + FN) if (TP + FN) != 0 else 0

    print("\nClass:", label)
    print("TP:", TP)
    print("FP:", FP)
    print("TN:", TN)
    print("FN:", FN)
    print("Accuracy:", round(accuracy, 4))
    print("Error Rate:", round(error_rate, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))

print("\nOverall Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Overall Error Rate:", round(1 - accuracy_score(y_test, y_pred), 4))
print("Macro Precision:", round(precision_score(y_test, y_pred, average="macro"), 4))
print("Macro Recall:", round(recall_score(y_test, y_pred, average="macro"), 4))
