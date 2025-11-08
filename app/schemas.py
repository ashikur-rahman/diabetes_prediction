# app/schemas.py

from pydantic import BaseModel, Field

class DiabetesInput(BaseModel):
    Pregnancies: float = Field(..., example=3)
    Glucose: float = Field(..., example=145)
    BloodPressure: float = Field(..., example=70)
    SkinThickness: float = Field(..., example=20)
    Insulin: float = Field(..., example=85)
    BMI: float = Field(..., example=33.6)
    DiabetesPedigreeFunction: float = Field(..., example=0.35)
    Age: float = Field(..., example=30)

class PredictionOutput(BaseModel):
    prediction: int
    result: str
    confidence: float
