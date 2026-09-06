from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime
from datetime import datetime
from .database import Base

class DataStreamItem(Base):
    __tablename__ = "data_stream"

    id = Column(Integer, primary_key=True, index=True)
    f1 = Column(Float, nullable=False)
    f2 = Column(Float, nullable=False)
    label = Column(Integer, nullable=False)
    is_in_replay_buffer = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version_tag = Column(String(50), unique=True, index=True)
    loss = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)