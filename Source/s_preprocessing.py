import os
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

class DataPreprocessing:
    def __init__(self,target=["Fuel_Type", "Transmission"]):
        self.df = None
        self.target=target
        log_folder = "C:/Users/User/Desktop/AI_Projects/Project_06/Log"
        os.makedirs(log_folder, exist_ok=True)
        log_file = os.path.join(log_folder, "preprocessing.log")
        logging.basicConfig(
            filename=log_file,
            filemode='a',
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )

    def load_data(self, input_path):
        try:
            self.df = pd.read_csv(input_path)
            logging.info(f"Dataset chaqirildi: {input_path}")
            return self
        except Exception as e:
            logging.error(f"Dataset yuklashda xatolik: {e}")

    def create_features(self):
        try:
            df = self.df.copy()
            df["Age"] = 2025 - df["Year"]
            df["Mileage_per_Year"] = df.apply(
                lambda row: row["Mileage"] / row["Age"] if row["Age"] > 0 else row["Mileage"],
                axis=1
            )
            conditions = []
            for i in range(len(df)):
                age = df.loc[i, "Age"]
                mileage = df.loc[i, "Mileage"]
                if (age == 0) or (age <= 3 and mileage < 40000):
                    condition = "Excellent"
                elif age == -1:
                    condition = "Excellent"
                elif age <= 7 and mileage < 100000:
                    condition = "Good"
                elif age > 20:
                    condition = "Worst"
                else:
                    condition = "Low"
                conditions.append(condition)
            df["Condition"] = conditions
            self.df = df
            logging.info("Yangi ustunlar yaratildi")
            return self
        except Exception as e:
            logging.error(f"Yangi ustun yaratishda xatolik: {e}")

    def missing_values(self):
        try:
            for col in self.df.columns:
                if self.df[col].isnull().any():
                    if self.df[col].dtype == "object":
                        self.df[col].fillna(self.df[col].mode()[0], inplace=True)
                    else:
                        self.df[col].fillna(self.df[col].mean(), inplace=True)
            logging.info("Bo'sh qiymatlar to'ldirildi")
            return self
        except Exception as e:
            logging.error(f"Missing values jarayonida xatolik: {e}")

    def encoding(self):
        try:
            encoder = LabelEncoder()
            target_mappings = {
                "Fuel_Type": {
                    "Gasoline": 0,
                    "Diesel": 1,
                    "Hybrid": 2,
                    "Electric": 3
                },
                "Transmission": {
                    "Manual": 0,
                    "Automatic": 1,
                    "CVT": 2
                }
            }
            for col in self.df.select_dtypes(include=["object"]).columns:
                if col in self.target:  
                    self.df[col] = self.df[col].map(target_mappings[col])
                else:
                    self.df[col] = encoder.fit_transform(self.df[col])

            logging.info("Encoding yakunlandi")
            return self

        except Exception as e:
            logging.error(f"Encodingda xatolik: {e}")

    def scaling(self, target=["Fuel_Type", "Transmission"]):
        try:
            scaler = MinMaxScaler()
            num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
            num_cols = [col for col in num_cols if col not in target]
            self.df[num_cols] = scaler.fit_transform(self.df[num_cols])
            logging.info("Scaling yakunlandi")
            return self
        except Exception as e:
            logging.error(f"Scaling jarayonida xatolik: {e}")

    def get_data(self):
        try:
            logging.info("Data olindi")
            return self.df
        except Exception as e:
            logging.error(f"Data olishda xatolik: {e}")

    def save_data(self, output_folder):
        try:
            os.makedirs(output_folder, exist_ok=True)
            output_path = os.path.join(output_folder, "preprocessed.csv")
            self.df.to_csv(output_path, index=False)
            print(f"Dataset bu yerga saqlandi --> {output_path}")
            logging.info(f"Data saqlandi --> {output_path}")
        except Exception as e:
            logging.error(f"Saqlash jarayonida xatolik: {e}")
