
import logging
import os
import pandas as pd
from tabulate import tabulate

log_folder=r"C:/Users/User/desktop/AI_Projects/Project_06/Log"
file_name=os.path.join(log_folder,"training.log")
os.makedirs(log_folder,exist_ok=True)
logging.basicConfig(
    filename=file_name,
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s-%(levelname)s-%(message)s"
)
logging.info(f"training logging boshlandi bu yrda {file_name}")


import numpy as np
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier,BaggingClassifier,StackingClassifier,VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

class Trainer:
    def __init__(self, df,target=["Fuel_Type","Transmission"]):
        self.df=df.copy()
        self.target=target
        logging.info(f"Class initilazed")

    def voting_hard(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        lr = LogisticRegression(max_iter=1000)
        dt = DecisionTreeClassifier()
        svm = SVC(probability=True)
        model = MultiOutputClassifier( VotingClassifier(estimators=[('lr', lr), ('dt', dt), ('svm', svm)],voting='hard'))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("Hard votin train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results
    
    def voting_soft(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        lr = LogisticRegression(max_iter=1000)
        dt = DecisionTreeClassifier()
        svm = SVC(probability=True)
        model = MultiOutputClassifier(VotingClassifier(estimators=[('lr', lr), ('dt', dt), ('svm', svm)],voting='soft'))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("Soft Voting train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results


    def random_forest(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(RandomForestClassifier( random_state=42))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("RandomForest train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results

    def decision_tree(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(DecisionTreeClassifier())
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("Decision Tree bilan train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results

    def xgboost(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier( XGBClassifier())
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info("XGboost bilan train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results

    def multiclass_ovr(self):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(OneVsRestClassifier(LogisticRegression()))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info(" train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results

    def multiclass_ovo(self,):
        y = self.df[self.target]
        x = self.df.drop(self.target, axis=1)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
        logging.info("Data X va Y ga ajratildi")
        model = MultiOutputClassifier(OneVsOneClassifier(SVC()))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        logging.info(" train va predict qilindi")
        results={}
        for i, col in enumerate(self.target):
            acc = accuracy_score(y_test[col], pred[:, i])
            print(f"{col} accuracy: {acc}")
            print(classification_report(y_test[col], pred[:, i]))
            logging.info(f"{col} accuracy: {acc}")
            results[col] = acc

        return results

    def save_results(self, model_name, results_dict):
        save_path = r"C:/Users/User/Desktop/AI_Projects/Project_06/Results/results.txt"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        rows = []
        for target, acc in results_dict.items():
            rows.append([model_name, target, round(acc, 3)])
        table_str = tabulate(rows,headers=["Model", "Target", "Accuracy"],tablefmt="grid")

        with open(save_path, "a", encoding="utf-8") as f:
            f.write(table_str + "\n\n")

        print("Natija saqlandi:", save_path)


