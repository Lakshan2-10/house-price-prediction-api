from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from typing import List

# Load your trained model
model = joblib.load("house_price_model.pkl")

app = FastAPI(title="House Price Prediction API", 
              description="API for predicting house prices based on features")

# Define input schema
class PredictionInput(BaseModel):
    square_footage: float
    bedrooms: float
    bathrooms: float
    age: float

class PredictionOutput(BaseModel):
    prediction: float
    confidence: float = None

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "House Price Prediction API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        # Convert input to model format
        features = np.array([[input_data.square_footage, 
                             input_data.bedrooms, 
                             input_data.bathrooms, 
                             input_data.age]])

        # Make prediction
        prediction = model.predict(features)[0]

        # For regression, we don't have confidence like in classification
        # You could calculate prediction interval if needed
        
        # Return prediction
        return PredictionOutput(prediction=prediction)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "LinearRegression",
        "problem_type": "regression",
        "features": ["square_footage", "bedrooms", "bathrooms", "age"]
    }
