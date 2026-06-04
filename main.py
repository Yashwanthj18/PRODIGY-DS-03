import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


df = pd.read_csv(r"C:\Users\yashw\OneDrive\Desktop\Projects 2\PRODIGY DS 03\Data\bank-full.csv", sep=';')


print("\nFIRST 5 ROWS:\n")
print(df.head())

print("\nDATASET INFORMATION:\n")
print(df.info())

label_encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object', 'string', 'category']).columns
for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column].astype(str))


X = df.drop('y', axis=1)

y = df['y']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)



y_pred = model.predict(X_test)



accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:\n")
print(accuracy)

print("\nCLASSIFICATION REPORT:\n")
print(classification_report(y_test, y_pred))



cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig(r"C:\Users\yashw\OneDrive\Desktop\Projects 2\PRODIGY DS 03\image\confusion_matrix.png")

plt.show()



plt.figure(figsize=(20,10))

plot_tree(
    model,
    filled=True,
    feature_names=X.columns,
    class_names=['No', 'Yes']
)

plt.title("Decision Tree Visualization")

plt.savefig(r"C:\Users\yashw\OneDrive\Desktop\Projects 2\PRODIGY DS 03\image\decision_tree.png")

plt.show()


importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance
)

plt.title("Feature Importance")

plt.savefig(r"C:\Users\yashw\OneDrive\Desktop\Projects 2\PRODIGY DS 03\image\feature_importance.png")

plt.show()



print("\nMachine Learning Project Completed Successfully!")
print("Charts saved inside images folder.")