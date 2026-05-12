import pandas as pd
import numpy as np
import json
import os

# Configuration from metadata
METADATA_PATH = os.path.join(os.path.dirname(__file__), "../deployment/pipeline_metadata.json")

def load_metadata():
    with open(METADATA_PATH, "r") as f:
        return json.load(f)

metadata = load_metadata()
FEATURE_COLUMNS = metadata["preprocessing"]["feature_columns"]
RAW_COLUMNS = metadata["preprocessing"]["raw_input_columns"]
ROLLING_WINDOW = metadata["preprocessing"]["rolling_window"]

def preprocess_sensor_history(history_list, scaler):
    """
    Takes a list of raw sensor dictionaries (oldest to newest) and returns 
    the fully preprocessed final row ready for ML inference.
    """
    # 1. Convert to DataFrame
    df = pd.DataFrame(history_list)
    
    # 2. Fix typo if it exists from MongoDB
    if "temprature" in df.columns and "temperature" not in df.columns:
        df.rename(columns={"temprature": "temperature"}, inplace=True)
        
    # Ensure required columns exist
    for col in RAW_COLUMNS:
        if col not in df.columns:
            # Fallback if somehow missing
            df[col] = 0.0
            
    # Keep only the raw input columns to start processing
    df = df[RAW_COLUMNS].copy()
    
    # 3. Calculate rolling means
    for col in RAW_COLUMNS:
        df[f"{col}_roll_mean{ROLLING_WINDOW}"] = df[col].rolling(window=ROLLING_WINDOW, min_periods=1).mean()
        
    # 4. Calculate rolling stds
    for col in RAW_COLUMNS:
        df[f"{col}_roll_std{ROLLING_WINDOW}"] = df[col].rolling(window=ROLLING_WINDOW, min_periods=1).std().fillna(0)
        
    # 5. Calculate diff1
    for col in RAW_COLUMNS:
        df[f"{col}_diff1"] = df[col].diff().fillna(0)
        
    # 6. Ensure order matches EXACTLY what the model expects
    df = df[FEATURE_COLUMNS]
    
    # 7. Take the LAST row (the latest reading with all its rolling history)
    latest_features = df.iloc[-1:].copy()
    
    # 8. Apply Scaler
    latest_features_scaled = scaler.transform(latest_features)
    
    return latest_features_scaled
