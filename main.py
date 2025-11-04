import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Cargar datos

train = pd.read_csv("train-data-utf8.csv", encoding="utf-8")
test = pd.read_csv("test-data-utf8.csv", encoding="utf-8")

train = train.dropna(subset=["message"])
test = test.dropna(subset=["message"])

train["label"] = train["label"].str.strip().str.lower()
test["label"] = test["label"].str.strip().str.lower()

print("Clases en el conjunto de entrenamiento:", train["label"].unique())
print("Conteo de clases en train:")
print(train["label"].value_counts())

# 2. Separar features y etiquetas
X_train = train["message"]
y_train = train["label"]
X_test = test["message"]
y_test = test["label"]

# 3. Vectorizar el texto
vectorizer = TfidfVectorizer(stop_words='english',lowercase=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Entrenar modelo
model = MultinomialNB()
model.fit(X_train_vec,y_train)

# 5. Evaluar modelo
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy del modelo: {accuracy:.4f}")

# 6. Función predict_message 
def predict_message(message):
    vectorized = vectorizer.transform([message])
    prob_spam = model.predict_proba(vectorized)[0][1]
    label = "spam" if prob_spam > 0.5 else "ham"
    return [float(prob_spam),label]

# 7. Prueba rápida
print(predict_message("Congratulations! You've won a free ticket"))
print(predict_message("Hey, are we still meeting for dinner?"))




