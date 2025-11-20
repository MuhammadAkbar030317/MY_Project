import sys
sys.path.append(r"C:/Users/User/Desktop/AI_Projects/Project_06/Source")
from feature_analysis import FeatureEngineering

fe = FeatureEngineering()
"""Filter method"""
(
    fe.load_data("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Preprocessed_data/preprocessed.csv")
      .filter(threshold=0.7, keep_top=6)
      .to_save("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Engineered_data","filtered.csv")
)
"""log_transform""" 
(
    fe.load_data("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Preprocessed_data/preprocessed.csv")
      .log_transform(threshold=0.8)
      .to_save("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Engineered_data","log_transformed.csv")
)
"""Wrapped method """
(
    fe.load_data("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Preprocessed_data/preprocessed.csv")
      .wrapped_with_dt(n_features=6)
      .to_save("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Engineered_data","wrapped.csv")
)
"""Embedded method"""
(
    fe.load_data("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Preprocessed_data/preprocessed.csv")
      .select_with_importance(top_n=5)
      .to_save("C:/Users/User/Desktop/AI_Projects/Project_06/Data/Engineered_data","embedded.csv")
)