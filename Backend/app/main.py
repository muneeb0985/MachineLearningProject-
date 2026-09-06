from fastapi import FastAPI, Depends, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel
import torch
import os

from .database import engine, Base, get_db
from .models import DataStreamItem, ModelVersion
from .cl_engine import load_or_create_model, run_continual_learning_step, MODEL_PATH

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Continual Learning Desktop Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class DataItemSchema(BaseModel):
    f1: float
    f2: float
    label: int

class PredictSchema(BaseModel):
    f1: float
    f2: float

@app.post("/ingest")
def ingest_data(item: DataItemSchema, db: Session = Depends(get_db)):
    db_item = DataStreamItem(f1=item.f1, f2=item.f2, label=item.label)
    db.add(db_item)
    db.commit()
    return {"message": "Data logged successfully"}

@app.post("/train")
def trigger_training(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_continual_learning_step)
    return {"message": "Continual learning background task initiated."}

@app.post("/predict")
def predict(data: PredictSchema):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=400, detail="Model has not been trained yet.")
    
    model = load_or_create_model()
    model.eval()
    
    inputs = torch.tensor([[data.f1, data.f2]], dtype=torch.float32)
    with torch.no_grad():
        outputs = model(inputs)
        predicted_class = torch.argmax(outputs, dim=1).item()
        
    return {"prediction": predicted_class}

@app.get("/status")
def get_status(db: Session = Depends(get_db)):
    total_data = db.query(DataStreamItem).count()
    replay_count = db.query(DataStreamItem).filter(DataStreamItem.is_in_replay_buffer == True).count()
    latest_version = db.query(ModelVersion).order_by(ModelVersion.id.desc()).first()
    
    return {
        "total_data_points": total_data,
        "replay_buffer_size": replay_count,
        "latest_version": latest_version.version_tag if latest_version else "None",
        "latest_loss": latest_version.loss if latest_version else None
    }