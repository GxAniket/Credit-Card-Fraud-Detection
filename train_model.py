from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix
)

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"creditcard.csv"
ART=ROOT/"artifacts"; ART.mkdir(exist_ok=True)

df=pd.read_csv(DATA)
X=df.drop(columns=["Class"]); y=df["Class"]

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.20,stratify=y,random_state=42
)

scaler=StandardScaler()
Xtr=scaler.fit_transform(X_train)
Xte=scaler.transform(X_test)

model=DecisionTreeClassifier(max_depth=6,random_state=42)
model.fit(Xtr,y_train)
prob=model.predict_proba(Xte)[:,1]

threshold=0.15384615384615385
pred=(prob>=threshold).astype(int)

log=LogisticRegression(max_iter=1000,class_weight="balanced",solver="liblinear",random_state=42)
log.fit(Xtr,y_train)
log_prob=log.predict_proba(Xte)[:,1]
log_pred=(log_prob>=0.5).astype(int)

metrics={
 "dataset_rows":int(len(df)),
 "fraud_count":int(y.sum()),
 "legit_count":int((y==0).sum()),
 "fraud_rate":float(y.mean()),
 "decision_tree":{
   "roc_auc":float(roc_auc_score(y_test,prob)),
   "average_precision":float(average_precision_score(y_test,prob)),
   "accuracy":float(accuracy_score(y_test,pred)),
   "precision":float(precision_score(y_test,pred)),
   "recall":float(recall_score(y_test,pred)),
   "f1":float(f1_score(y_test,pred)),
   "threshold":threshold,
   "cm":confusion_matrix(y_test,pred).tolist()
 },
 "logistic_regression":{
   "roc_auc":float(roc_auc_score(y_test,log_prob)),
   "average_precision":float(average_precision_score(y_test,log_prob)),
   "accuracy":float(accuracy_score(y_test,log_pred)),
   "precision":float(precision_score(y_test,log_pred)),
   "recall":float(recall_score(y_test,log_pred)),
   "f1":float(f1_score(y_test,log_pred)),
   "cm":confusion_matrix(y_test,log_pred).tolist()
 }
}
joblib.dump({"model":model,"scaler":scaler,"threshold":threshold,"features":X.columns.tolist()},ART/"decision_tree.joblib")
joblib.dump({"model":log,"scaler":scaler,"features":X.columns.tolist()},ART/"logistic_regression.joblib")
(ART/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
print(json.dumps(metrics,indent=2))
