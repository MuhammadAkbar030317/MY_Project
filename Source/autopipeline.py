
import logging
import os
import pandas as pd
from tabulate import tabulate
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier


class AutoPipeline:
    def __init__(self, data_path, target_cols, log_path):
        """
        Auto Pipeline Class
        """
        self.data_path = data_path
        self.target_cols = target_cols
        self.log_path = log_path

        os.makedirs(log_path, exist_ok=True)
        file_name = os.path.join(log_path, "autopipeline.log")

        logging.basicConfig(
            filename=file_name,
            filemode="a",
            level=logging.INFO,
            format="%(asctime)s-%(levelname)s-%(message)s"
        )
        logging.info(f"AutoPipeline boshlandi. Log fayl: {file_name}")

        self.df = pd.read_csv(self.data_path)
        logging.info("Dataset yuklandi.")

    def preprocess(self):
        """
        x va y yaratish + categorical/numeric ajratish
        """
        self.x = self.df.drop(columns=self.target_cols)
        self.y = self.df[self.target_cols]

        self.categorical_cols = self.x.select_dtypes(include=["object"]).columns.tolist()
        self.numeric_cols = self.x.select_dtypes(exclude=["object"]).columns.tolist()

        logging.info("Preprocess bajarildi.")

    def build_pipeline(self):
        """
        Pipeline: OneHot + RandomForest
        """
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.categorical_cols),
                ("num", "passthrough", self.numeric_cols)
            ]
        )

        model = MultiOutputClassifier(
            RandomForestClassifier(random_state=42, n_jobs=-1)
        )

        self.pipeline = Pipeline(steps=[
            ("preprocess", self.preprocessor),
            ("model", model)
        ])

        logging.info("Pipeline yaratildi.")

    def tune(self):
        """
        GridSearchCV orqali tuning
        """
        param_grid = {
            "model__estimator__n_estimators": [100, 200, 300],
            "model__estimator__max_depth": [None, 10, 20],
            "model__estimator__min_samples_split": [2, 5],
            "model__estimator__max_features": ["sqrt", "log2"]
        }

        self.grid = GridSearchCV(
            estimator=self.pipeline,
            param_grid=param_grid,
            cv=3,
            scoring="accuracy",
            n_jobs=-1,
            verbose=2
        )

        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            self.x, self.y,
            test_size=0.3,
            random_state=42
        )

        self.grid.fit(self.x_train, self.y_train)

        logging.info("GridSearch tugadi.")
        logging.info(f"BEST PARAMS: {self.grid.best_params_}")

        print("\n BEST PARAMS:")
        print(self.grid.best_params_)

    def evaluate(self):
        """
        Natijalarni chiqarish
        """
        best_model = self.grid.best_estimator_
        preds = best_model.predict(self.x_test)

        for i, col in enumerate(self.target_cols):
            print(f"\n {col} natijasi")
            print("Accuracy:", accuracy_score(self.y_test[col], preds[:, i]))
            print(classification_report(self.y_test[col], preds[:, i]))

    def run(self):
        """
        Hammasini ketma-ket ishlatish
        """
        self.preprocess()
        self.build_pipeline()
        self.tune()
        self.evaluate()
