import pandas as pd
import numpy as np
import os, sys
import joblib


sys.path.append(r"C:/Users/User/Desktop/AI_Projects/Project_06/Source")
from train import Trainer

df=pd.read_csv(r"C:/Users/User/desktop/AI_Projects/Project_06/Data/Preprocessed_data/preprocessed.csv")
trainer = Trainer(df, target=["Fuel_Type", "Transmission"])

print("--> Multi-output RandomForest")
rf_results = trainer.random_forest()
trainer.save_results("RandomForest", rf_results)

print("--> Multi-output DecisionTree")
dt_results = trainer.decision_tree()
trainer.save_results("DecisionTree", dt_results)

print("--> Multi-output XGBoost")
xgb_results = trainer.xgboost()
trainer.save_results("XGBoost", xgb_results)

print("--> Multi-output OVR")
ovr_results = trainer.multiclass_ovr()
trainer.save_results("OVR", ovr_results)

print("--> Multi-output OVO")
ovo_results = trainer.multiclass_ovo()
trainer.save_results("OVO", ovo_results)

print("--> Multi-output Voting hard")
voting_results = trainer.voting_hard()
trainer.save_results("Hard Voting", voting_results)

print("--> Multi-output Voting soft")
soft_results = trainer.voting_soft()
trainer.save_results("Soft Voting", soft_results)










best_model = 

joblib.dump(best_model, "best_model.joblib")
print("Model saved!")

