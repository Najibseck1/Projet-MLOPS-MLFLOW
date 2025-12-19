import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("http://mlflow-web:5000")
mlflow.set_experiment("iris-classification")

db = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    db.data, db.target, test_size=0.2, random_state=42, stratify=db.target
)

params = {"n_estimators": 200, "random_state": 42}

with mlflow.start_run(run_name="rf-manual-log"):
    # log paramètres
    mlflow.log_params(params)

    # train
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # eval
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    mlflow.log_metric("accuracy", acc)

    # log le modèle comme ARTIFACT (clé pour ton problème)
    mlflow.sklearn.log_model(model, artifact_path="model")

    print("Run terminé. accuracy =", acc)
