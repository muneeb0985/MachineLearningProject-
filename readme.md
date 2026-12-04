# Continual Learning Engine (Desktop App)

A production-grade Continual Learning (CL) desktop application built with **FastAPI**, **PyTorch**, **React (Tailwind CSS)**, and **Microsoft SQL Server**. The application addresses catastrophic forgetting on streaming financial data by implementing an **Experience Replay Memory Buffer** to incrementally updating a  neural network weights without full retraining it from scratch

---

## 1. Project Overview & Summary

### Core Objective

Standard machine learning models suffer from **catastrophic forgetting** — when fine-tuned on new data, they overwrite previously learned patterns. This system provides an automated desktop solution that continually ingests live data points into an **MS SQL Server** instance, triggers background retraining using **PyTorch**, updates serialized weights on disk (`latest_cl_model.pt`), and retains old concepts alongside new input streams.

### How Experience Replay Works

1. **Stream Ingestion** — Raw feature samples ($f_1, f_2$) are logged to the `data_stream` database table via HTTP requests.
2. **Buffer Fetching** — During a retraining trigger, the engine queries unlearned stream records along with historical exemplar samples marked in the replay buffer (`is_in_replay_buffer = 1`).
3. **Combined Training Epochs** — A PyTorch neural network optimizes its parameters on this hybrid dataset (New Data + Memory Buffer), maintaining old performance while learning new trends.
4. **Memory Retention & Checkpointing** — A subset of new data is randomly flagged into long-term replay memory, and checkpoint metadata is committed to the `model_versions` table.

---

## 2. Packages & Dependencies

Before running the application, make sure you have **Python 3.9+**, **Node.js 18+**, and **Microsoft SQL Server** installed.

### Frontend Packages (React)

Run the following commands in your `Frontend` directory:

```bash
npm create vite@latest frontend -- --template react
cd frontend
npm install
npm install axios
npm run dev
```

### Backend Packages (Python)

Run the following command in your `Backend` directory:

```bash
pip install fastapi uvicorn sqlalchemy pyodbc torch pydantic
```

---

## 3. System Architecture

```
                          ┌─────────────────────────────────────────────┐
                          │              REACT FRONTEND UI               │
                          │ (Dashboard Metrics, Stream Ingestion,        │
                          │  Training Trigger, Inference)                │
                          └─────────────────────┬─────────────────────────┘
                                                │
                                  HTTP API Calls (Axios / JSON)
                                                │
                                                ▼
                          ┌─────────────────────────────────────────────┐
                          │               FASTAPI BACKEND                │
                          │  (Async Routes, Background Processing Queue) │
                          └───────────────┬───────────────┬──────────────┘
                                          │               │
                       SQLAlchemy ORM (pyodbc)     PyTorch Loop
                                          │               │
                                          ▼               ▼
                    ┌───────────────────────────┐  ┌───────────────────────────┐
                    │    SQL SERVER DATABASE     │  │       PYTORCH CORE        │
                    │ (FINANCE.dbo.data_stream   │  │ (Experience Replay Engine,│
                    │  & dbo.model_versions)     │  │   latest_cl_model.pt)     │
                    └───────────────────────────┘  └───────────────────────────┘
```

**Flow summary:**
- The **React Frontend** sends HTTP requests (via Axios) to the FastAPI backend for data ingestion, training triggers, and inference.
- The **FastAPI Backend** exposes async routes and manages a background processing queue.
- The backend writes/reads stream and model version records to **SQL Server** via SQLAlchemy (pyodbc).
- The backend also drives the **PyTorch Core**, which runs the Experience Replay Engine and persists weights to `latest_cl_model.pt`.

---

## 4. Application Screenshot

![Application UI](pic01.png)


*Continual Learning System Dashboard showing real-time stream data metrics, experience replay status, incremental training triggers, and model inference testing.*
---

## 5. DataStorage

![DataStore UI](pic02.png)


*data_stream SQL Database Table showing ingested feature records (f1, f2), target labels, timestamps, and experience replay buffer flags (is_in_replay_buffer).*
--
