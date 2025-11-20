import logging
import os
log_folder="C:/Users/User/Desktop/AI_Projects/Project_06/Log"
log_file = os.path.join(log_folder, 'feature_enginering.log')
os.makedirs(log_folder, exist_ok=True)

logging.basicConfig(
    filename=log_file,
    filemode='a', 
    level=logging.INFO,
    format="%(asctime)s-%(levelname)s-%(message)s"
)

import os
import logging
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.feature_selection import RFE

class FeatureEngineering:
    def __init__(self, df=None, target=["Fuel_Type", "Transmission"]):
        self.df = df
        self.target = target
        logging.info("Initialized")

    def load_data(self, input_path):
        try:
            self.df = pd.read_csv(input_path)
            logging.info(f"Dataset chaqirildi: {input_path}")
            return self
        except Exception as e:
            logging.error(f"Dataset yuklashda xatolik: {e}")

    def log_transform(self, threshold=0.8):
        try:
            skewness = self.df.skew()
            features_log = skewness[(skewness >= threshold)].index.tolist()
            print(features_log)
            for col in features_log:
                if (self.df[col] > 0).all():
                    self.df[col] = np.log1p(self.df[col])
            logging.info("Log transform qilindi")
            return self
        except Exception as e:
            logging.error("Xatolik ro'y berdi")

    def filter(self, threshold=0.7, keep_top=None):
        try:
            corr_matrix = self.df.corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
            self.df_filtered = self.df.drop(columns=to_drop)

            if keep_top is not None:
                variances = self.df_filtered.var().sort_values(ascending=False)
                top_cols = variances.head(keep_top).index
                self.df_filtered = self.df_filtered[top_cols]
                logging.info(f"mana bu ustunlar filter methodi yordamida tanlab olindi --> {self.df_filtered[top_cols]}")

            print("\nOriginal shape:", self.df.shape)
            print("Shape after dropping correlated features:", self.df_filtered.shape)
            self.df = self.df_filtered
            logging.info("Filter bo'yicha ustunlar saqlab olindi")
            return self

        except Exception as e:
            logging.error(f"Xatolik ro'y berdi: {e}")

    def wrapped_with_dt(self, n_features=5):
        try:
            X = self.df.drop(self.target, axis=1)
            y = self.df[self.target]
            model = DecisionTreeRegressor()
            rfe = RFE(model, n_features_to_select=n_features)
            rfe.fit(X, y)
            selecteds = X.columns[rfe.support_].tolist()
            print("Selected features:", selecteds)
            self.df = self.df[selecteds + self.target]
            logging.info("Wrapped methodi bo'yicha ma'lumotlar tugallandi")
            return self
        except Exception as e:
            logging.error(f"Xatolik yuz berdi: {e}")

    def select_with_importance(self, top_n=5):
        try:
            X = self.df.drop(self.target, axis=1)
            y = self.df[self.target]
            dt = DecisionTreeRegressor(random_state=42)
            dt.fit(X, y)
            importance = pd.DataFrame({
                "Feature": X.columns,
                "Importance": dt.feature_importances_
            }).sort_values(by="Importance", ascending=False)
            print(importance)
            top_features = importance["Feature"].head(top_n).tolist()
            print("Tanlangan ustunlar:", top_features)
            self.df = self.df[top_features + self.target]
            logging.info("Jarayon to'g'ri bajarildi")
            return self
        except Exception as e:
            logging.error(f"Xatolik yuz berdi: {e}")

    def to_save(self, out_folder, file_name):
        try:
            os.makedirs(out_folder, exist_ok=True)
            output_path = os.path.join(out_folder, file_name)
            self.df.to_csv(output_path, index=False)
            logging.info("File saqlandi")
            print(f" Data saved to --> {output_path}")
            return self.df
        except Exception as e:
            logging.error("Xatolik ro'y berdi")
