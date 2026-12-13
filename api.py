import os
from pathlib import Path
import joblib
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
app=FastAPI(title='ModelGuard local scoring')
class Applicant(BaseModel):
    utilisation:float=Field(ge=0,le=2)
    debt_ratio:float=Field(ge=0,le=1)
    missed_payments:int=Field(ge=0,le=100)
@app.get('/health')
def health():
    return {'model_available':Path(os.getenv('MODEL_PATH','outputs/champion.joblib')).is_file()}
@app.post('/predict')
def predict(a:Applicant):
    path=Path(os.getenv('MODEL_PATH','outputs/champion.joblib'))
    if not path.is_file(): raise HTTPException(503,'Model unavailable')
    model=joblib.load(path) # trusted local artifact only
    return {'illustrative_pd':float(model.predict_proba([[a.utilisation,a.debt_ratio,a.missed_payments]])[0,1]),'synthetic_model':True}
