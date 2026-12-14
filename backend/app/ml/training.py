from time import perf_counter
from uuid import uuid4
import numpy as np
import pandas as pd
import joblib
from fastapi import HTTPException
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, roc_curve, mean_absolute_error, mean_squared_error, r2_score
from ..schemas.models import TrainRequest
from ..services.dataset_service import get_dataset
from ..services.storage import model_path

CLASSIFIERS = {
 "logistic_regression": (LogisticRegression(max_iter=1000), {"model__C":[.1,1,10]}),
 "decision_tree_classifier": (DecisionTreeClassifier(random_state=42), {"model__max_depth":[None,4,8],"model__min_samples_split":[2,5]}),
 "random_forest_classifier": (RandomForestClassifier(random_state=42,n_jobs=-1), {"model__n_estimators":[80,150],"model__max_depth":[None,8]}),
 "knn": (KNeighborsClassifier(), {"model__n_neighbors":[3,5,7],"model__weights":["uniform","distance"]}),
 "naive_bayes": (GaussianNB(), {"model__var_smoothing":[1e-9,1e-8]}),
 "svm": (SVC(probability=True,random_state=42), {"model__C":[.5,1,5],"model__kernel":["rbf","linear"]}),
}
REGRESSORS = {
 "linear_regression": (LinearRegression(), {"model__fit_intercept":[True,False]}),
 "polynomial_regression": (Pipeline([("poly",PolynomialFeatures(include_bias=False)),("linear",LinearRegression())]), {"model__poly__degree":[2,3]}),
 "decision_tree_regressor": (DecisionTreeRegressor(random_state=42), {"model__max_depth":[None,4,8],"model__min_samples_split":[2,5]}),
 "random_forest_regressor": (RandomForestRegressor(random_state=42,n_jobs=-1), {"model__n_estimators":[80,150],"model__max_depth":[None,8]}),
 "svr": (SVR(), {"model__C":[.5,1,5],"model__kernel":["rbf","linear"],"model__epsilon":[.1,.2]}),
}


def val(x):
    return x.item() if hasattr(x, "item") else x


def preprocessor(X):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    parts = []
    if num:
        parts.append(("numeric", Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]), num))
    if cat:
        parts.append(("categorical", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(parts), num, cat


def train_model(request: TrainRequest) -> dict:
    df, _ = get_dataset(request.dataset_id)
    if request.target_column not in df or any(c not in df for c in request.feature_columns):
        raise HTTPException(422, "Target or feature column is not in this dataset.")
    if request.target_column in request.feature_columns:
        raise HTTPException(422, "Target column cannot also be a feature.")
    df = df.drop_duplicates().dropna(subset=[request.target_column])
    if len(df) < 12:
        raise HTTPException(422, "Use at least 12 unique, non-empty rows.")
    X, y = df[request.feature_columns], df[request.target_column]
    if request.task == "classification":
        if y.nunique() < 2 or y.value_counts().min() < 2:
            raise HTTPException(422, "Classification needs two classes with at least two examples each.")
        algorithms, scoring, stratify = CLASSIFIERS, "f1_weighted", y
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise HTTPException(422, "Regression requires a numeric target column.")
        algorithms, scoring, stratify = REGRESSORS, "neg_root_mean_squared_error", None
    if request.algorithm not in algorithms:
        raise HTTPException(422, "Selected algorithm does not support this task.")
    try:
        Xt, Xv, yt, yv = train_test_split(X,y,test_size=request.test_size,random_state=42,stratify=stratify)
    except ValueError as exc:
        raise HTTPException(422, f"Could not split this dataset: {exc}") from exc
    prep, numeric, categorical = preprocessor(X)
    estimator, grid = algorithms[request.algorithm]
    pipe = Pipeline([("preprocessor",prep),("model",estimator)])
    cv = min(3, int(yt.value_counts().min()) if request.task == "classification" else len(yt))
    if cv < 2:
        raise HTTPException(422, "Too few rows for cross-validation.")
    started = perf_counter()
    try:
        search = GridSearchCV(pipe,grid,cv=cv,scoring=scoring,n_jobs=-1,error_score="raise").fit(Xt,yt)
    except Exception as exc:
        raise HTTPException(422, f"Training failed: {str(exc)[:160]}") from exc
    prediction = search.best_estimator_.predict(Xv)
    if request.task == "classification":
        precision, recall, f1, _ = precision_recall_fscore_support(yv,prediction,average="weighted",zero_division=0)
        labels = sorted(pd.Series(yv).astype(str).unique())
        metrics = {"accuracy":float(accuracy_score(yv,prediction)),"precision":float(precision),"recall":float(recall),"f1":float(f1)}
        charts = {"confusion_matrix":{"labels":labels,"matrix":confusion_matrix(pd.Series(yv).astype(str),pd.Series(prediction).astype(str),labels=labels).tolist()}}
        try:
            scores = search.best_estimator_.predict_proba(Xv)
            if len(search.best_estimator_.classes_) == 2:
                binary=(np.asarray(yv)==search.best_estimator_.classes_[1]).astype(int)
                metrics["roc_auc"]=float(roc_auc_score(binary,scores[:,1]))
                fpr,tpr,_=roc_curve(binary,scores[:,1])
                charts["roc_curve"]=[{"fpr":float(a),"tpr":float(b)} for a,b in zip(fpr,tpr)]
        except Exception:
            metrics["roc_auc"]=None
    else:
        mse=mean_squared_error(yv,prediction)
        metrics={"mae":float(mean_absolute_error(yv,prediction)),"mse":float(mse),"rmse":float(np.sqrt(mse)),"r2":float(r2_score(yv,prediction))}
        pts=[{"actual":float(a),"predicted":float(b),"residual":float(a-b)} for a,b in zip(yv,prediction)]
        charts={"actual_vs_predicted":pts,"residuals":pts}
    model_id=uuid4().hex
    meta={"model_id":model_id,"dataset_id":request.dataset_id,"target_column":request.target_column,"feature_columns":request.feature_columns,"task":request.task,"algorithm":request.algorithm,"numeric_features":numeric,"categorical_features":categorical,"test_size":request.test_size,"best_params":{k:val(v) for k,v in search.best_params_.items()},"best_cv_score":float(search.best_score_),"training_time":round(perf_counter()-started,3),"metrics":metrics}
    joblib.dump({"pipeline":search.best_estimator_,"metadata":meta},model_path(model_id))
    return {**meta,"charts":charts,"rows_used":len(df),"train_rows":len(Xt),"test_rows":len(Xv)}


def model_metadata(model_id: str) -> dict:
    path=model_path(model_id)
    if not path.exists(): raise HTTPException(404,"Trained model not found.")
    return joblib.load(path)["metadata"]


def predict(model_id: str, values: dict) -> dict:
    path=model_path(model_id)
    if not path.exists(): raise HTTPException(404,"Trained model not found.")
    artifact=joblib.load(path); meta=artifact["metadata"]
    missing=[f for f in meta["feature_columns"] if f not in values]
    if missing: raise HTTPException(422,f"Missing values for: {', '.join(missing)}")
    row=pd.DataFrame([{f:values[f] for f in meta["feature_columns"]}])
    try:
        pipeline=artifact["pipeline"]; result=pipeline.predict(row)[0]
        response={"prediction":val(result),"task":meta["task"]}
        if meta["task"]=="classification" and hasattr(pipeline,"predict_proba"):
            probs=pipeline.predict_proba(row)[0]
            response["confidence"]=float(np.max(probs))
            response["probabilities"]={str(k):float(v) for k,v in zip(pipeline.classes_,probs)}
        return response
    except Exception as exc:
        raise HTTPException(422,"Could not predict; check each input value.") from exc
