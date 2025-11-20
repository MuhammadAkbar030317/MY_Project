import os
import sys
sys.path.append(r"C:/Users/User/Desktop/AI_Projects/Project_06/Source")
from autopipeline import AutoPipeline

pipeline = AutoPipeline(
    data_path="C:/Users/User/Desktop/AI_Projects/Project_06/Data/Preprocessed_data/preprocessed.csv",
    target_cols=["Fuel_Type", "Transmission"],
    log_path="C:/Users/User/desktop/AI_Projects/Project_06/Log"
)

pipeline.run()