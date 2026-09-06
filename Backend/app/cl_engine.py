import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from .database import SessionLocal
from .models import DataStreamItem, ModelVersion

class SimpleClassifier(nn.Module):
    def __init__(self):
        super(SimpleClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )
        
    def forward(self, x):
        return self.net(x)

MODEL_PATH = "latest_cl_model.pt"

def load_or_create_model():
    model = SimpleClassifier()
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH))
    return model

def run_continual_learning_step(batch_size: int = 16, epochs: int = 5):
    """
    Executes Continual Learning using Experience Replay inside an isolated thread session.
    """
    db = SessionLocal()
    try:
        new_data = db.query(DataStreamItem).all()
        if len(new_data) < 4:
            print("Not enough new data to run retraining step (requires at least 4 items).")
            return

        replay_data = db.query(DataStreamItem).filter(DataStreamItem.is_in_replay_buffer == True).all()
        training_set = new_data + replay_data
        
        inputs = torch.tensor([[item.f1, item.f2] for item in training_set], dtype=torch.float32)
        labels = torch.tensor([item.label for item in training_set], dtype=torch.long)

        model = load_or_create_model()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)

        model.train()
        final_loss = 0.0
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            final_loss = loss.item()
        torch.save(model.state_dict(), MODEL_PATH)
        for item in new_data:
            if random.random() < 0.3:
                item.is_in_replay_buffer = True
        version_id = f"v_{len(db.query(ModelVersion).all()) + 1}"
        db.add(ModelVersion(version_tag=version_id, loss=final_loss))
        db.commit()
        print(f"Continual Learning Complete. Model updated to {version_id} with loss: {final_loss:.4f}")
    except Exception as e:
        db.rollback()
        print(f"Error during training step: {e}")
    finally:
        db.close()