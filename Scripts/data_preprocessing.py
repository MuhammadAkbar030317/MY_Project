import sys
sys.path.append(r"C:/Users/User/Desktop/AI_Projects/Project_06/Source")
from s_preprocessing import DataPreprocessing
preprocessor=DataPreprocessing()
preprocessor.load_data("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Raw_data/raw_data.csv")
preprocessor.create_features()
preprocessor.missing_values()
preprocessor.encoding()
preprocessor.scaling()
preprocessor.get_data()
preprocessor.save_data("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Preprocessed_data")