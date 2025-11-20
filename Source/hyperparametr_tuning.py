import logging , os, sys 
import pandas as pd

log_folder=r"C:/Users/User/desktop/AI_Projects/Project_06/Log"
file_name=os.path.join(log_folder,"hyperparametr.log")
os.makedirs(log_folder,exist_ok=True)
logging.basicConfig(
    filename=file_name,
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s-%(levelname)s-%(message)s"
)
logging.info(f"training logging boshlandi bu yrda {file_name}")


# import numpy as np
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,BaggingClassifier,StackingClassifier,VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

class HyperParametrTrainer:
    def __init__(self, df,target=["Fuel_Type","Transmission"]):
        self.df=df.copy()
        self.target=target
        logging.info(f"Class initilazed")


    def random_forest(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100,max_depth=None, min_samples_split=3, max_features="sqrt", min_samples_leaf=1, bootstrap=True, random_state=42,n_jobs=-1))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("RandomForest train va predict qilindi")
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")

    def decision_tree(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(DecisionTreeClassifier(max_depth=None, min_samples_split=3, min_samples_leaf=1, random_state=42))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("Decision Tree bilan train va predict qilindi")
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")

    def xgboost(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier( XGBClassifier(n_estimators=200,learning_rate=0.1,max_depth=None,subsample=0.8,colsample_bytree=0.8,objective="binary:logistic" ))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("Decision Tree bilan train va predict qilindi")
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")

    def multiclass_ovr(self,lr_params=None):
        if lr_params is None:
            lr_params = {"C": 1.0,"penalty": "l2","solver": "lbfgs","max_iter": 2000,"class_weight": None}
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(OneVsRestClassifier(LogisticRegression(**lr_params)))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info(" train va predict qilindi")
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")

    def multiclass_ovo(self,svc_params=None):
        if svc_params is None:
            svc_params = {"kernel": "rbf","C": 1.0, "gamma": "scale","random_state": 42}
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(OneVsOneClassifier(SVC(**svc_params)))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info(" train va predict qilindi")
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
    
from imblearn.over_sampling import SMOTE

class Imbalance:
    def __init__(self, df,target=["Fuel_Type","Transmission"]):
        self.df=df.copy()
        self.target=target
        logging.info(f"Class initilazed")
    def balanced(self):
        x=self.df.drop(["Fuel_Type","Transmission"],axis=1)
        self.df["combined"]=self.df["Fuel_Type"].astype(str) + "_" + self.df["Transmission"].astype(str)
        smote = SMOTE(k_neighbors=3,random_state=42)
        x_smote, y_smote = smote.fit_resample(x, df["combined"])
        y_smote = y_smote.str.split("_", expand=True)
        y_smote.columns = ["Fuel_Type", "Transmission"]
        x=x_smote
        y=y_smote
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100,max_depth=None, min_samples_split=3, max_features="sqrt", min_samples_leaf=1, bootstrap=True, random_state=42,n_jobs=-1))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("RandomForest train va predict qilindi")
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")











import logging , os
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,BaggingClassifier,VotingClassifier,StackingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report


class HyperParametrGrid:
    def __init__(self, df,target=["Fuel_Type","Transmission"]):
        self.df=df.copy()
        self.target=target

    def split(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        return train_test_split(x, y, test_size=0.3, random_state=42)

    def running(self, estimator, param_grid):
        x_train, x_test, y_train, y_test = self.split()
        model = GridSearchCV(estimator, param_grid, cv=3, n_jobs=-1)
        model.fit(x_train, y_train)

        best = model.best_estimator_
        pred = best.predict(x_test)

        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))

    def random_forest(self):
        est = MultiOutputClassifier(RandomForestClassifier())
        grid = {
            "estimator__n_estimators":[100,200],
            "estimator__max_depth":[None,10],
            "estimator__min_samples_split":[2,3],
            "estimator__max_features":["sqrt","log2"]
        }
        self.running(est, grid)
    
    def decision_tree(self):
        est = MultiOutputClassifier(DecisionTreeClassifier())
        grid = {
            "estimator__max_depth":[None,10],
            "estimator__min_samples_split":[2,3],
            "estimator__min_samples_leaf":[1,2]
        }
        self.running(est, grid)

    def xgboost(self):
        est = MultiOutputClassifier(XGBClassifier())
        grid = {
            "estimator__n_estimators":[100,200],
            "estimator__learning_rate":[0.05,0.1],
            "estimator__max_depth":[3,6]
        }
        self.running(est, grid)

    def multiclass_ovr(self):
        est = MultiOutputClassifier(OneVsRestClassifier(LogisticRegression()))
        grid = {
            "estimator__estimator__C":[0.1,1,5],
            "estimator__estimator__solver":["lbfgs"],
            "estimator__estimator__max_iter":[1000]
        }
        self.running(est, grid)

    def multiclass_ovo(self):
        est = MultiOutputClassifier(OneVsOneClassifier(SVC()))
        grid = {
            "estimator__estimator__C":[0.1,1,5],
            "estimator__estimator__kernel":["rbf","linear"],
            "estimator__estimator__gamma":["scale"]
        }
        self.running(est, grid)

    def bagging(self):
        base = DecisionTreeClassifier()

        est = MultiOutputClassifier(
            BaggingClassifier(base_estimator=base)
        )

        grid = {
            "estimator__n_estimators":[50,100],
            "estimator__max_samples":[0.5,1.0],
            "estimator__max_features":[0.5,1.0],
            "estimator__bootstrap":[True, False]
        }

        self.running(est, grid)

    
    def voting(self):
        clf1 = LogisticRegression()
        clf2 = SVC(probability=True)
        clf3 = RandomForestClassifier()

        est = MultiOutputClassifier(
            VotingClassifier(
                estimators=[("lr", clf1), ("svc", clf2), ("rf", clf3)],
                voting="soft"
            )
        )

        grid = {
            "estimator__lr__C":[0.1,1],
            "estimator__svc__C":[0.5,1],
            "estimator__rf__n_estimators":[100,200]
        }

        self.running(est, grid)

    def stacking(self):
        base1 = LogisticRegression()
        base2 = SVC(probability=True)
        base3 = RandomForestClassifier()
        final = LogisticRegression()

        est = MultiOutputClassifier(
            StackingClassifier(
                estimators=[
                    ("lr", base1),
                    ("svc", base2),
                    ("rf", base3),
                ],
                final_estimator=final
            )
        )

        grid = {
            "estimator__final_estimator__C":[0.1,1],
            "estimator__rf__n_estimators":[100,200]
        }

        self.running(est, grid)
