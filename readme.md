
# 🧠 Continual Learning Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![SQL Server](https://img.shields.io/badge/Microsoft%20SQL%20Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)

### An Incremental Learning System Powered by Experience Replay

A desktop-based Continual Learning application that learns from incoming financial data streams while retaining previously learned patterns through an Experience Replay Memory Buffer and PyTorch neural networks.

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [The Problem: Catastrophic Forgetting](#-the-problem-catastrophic-forgetting)
- [Project Objectives](#-project-objectives)
- [Core Features](#-core-features)
- [How Experience Replay Works](#-how-experience-replay-works)
- [System Architecture](#-system-architecture)
- [Continual Learning Workflow](#-continual-learning-workflow)
- [Technology Stack](#-technology-stack)
- [Database Design](#-database-design)
- [Model Checkpointing](#-model-checkpointing)
- [Application Screenshots](#-application-screenshots)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#-running-the-application)
- [Project Structure](#-project-structure)
- [Technical Concepts Demonstrated](#-technical-concepts-demonstrated)
- [Future Improvements](#-future-improvements)
- [About the Project](#-about-the-project)

---

## 📖 Overview

The **Continual Learning Engine** is a desktop application that demonstrates how machine learning models can continuously learn from new data without completely retraining from scratch.

Traditional machine learning models are generally trained on fixed datasets. When new data becomes available, updating the model using only recent observations can cause it to lose patterns learned from previous data. This problem is known as **Catastrophic Forgetting**.

To address this challenge, the application implements an **Experience Replay Memory Buffer** using PyTorch.

The system continuously:

1. Collects incoming financial observations.
2. Stores streaming data in Microsoft SQL Server.
3. Retains selected historical examples in replay memory.
4. Combines new observations with previously retained samples.
5. Updates the existing neural network through incremental training.
6. Saves updated model weights for future inference.

### Application Components

| Component | Responsibility |
|---|---|
| React | Interactive desktop dashboard and frontend |
| FastAPI | Backend API and application coordination |
| PyTorch | Neural network training and inference |
| Experience Replay | Retention of previously learned examples |
| Microsoft SQL Server | Persistent storage for streaming data and model metadata |

**Main Goal:** Build a system that adapts to evolving data streams while reducing the impact of catastrophic forgetting.

---

## ⚠️ The Problem: Catastrophic Forgetting

Catastrophic forgetting occurs when a neural network learns new information and, in the process, loses some knowledge acquired during previous training.

Consider a financial prediction model that initially learns patterns from historical observations. Later, new financial data arrives, and the model is updated using only the latest observations.

The model may become better at recognizing new patterns but worse at recognizing older ones.

### Traditional Training vs. Continual Learning

| Traditional Retraining | Continual Learning with Experience Replay |
|---|---|
| Often requires retraining using historical data. | Learns incrementally from new and retained examples. |
| Can involve expensive full retraining. | Uses a selected memory buffer during updates. |
| May require repeated access to historical data. | Retains selected historical examples for replay. |
| Updates can overwrite previously learned patterns. | Replay helps reduce catastrophic forgetting. |

### 💡 Project Solution

This project uses Experience Replay to combine two types of training data:

**1. New Data**
- Recently received observations from the financial data stream.
- Contains new patterns that the model needs to learn.

**2. Replay Memory**
- Selected historical examples retained from previous training stages.
- Allows the model to revisit previously learned information.

The neural network trains on this combined dataset, helping it learn new patterns while retaining knowledge from previous observations.

> **Note:** Experience Replay helps reduce catastrophic forgetting, but it does not guarantee that all previously learned knowledge will be preserved.

---

## 🎯 Project Objectives

- Implement a practical Continual Learning workflow.
- Understand and address catastrophic forgetting.
- Build an Experience Replay Memory Buffer.
- Ingest incoming data through REST APIs.
- Store streaming observations in Microsoft SQL Server.
- Train neural networks incrementally using PyTorch.
- Retain selected historical samples for future training.
- Maintain model checkpoints and version metadata.
- Provide an interactive dashboard for monitoring the learning process.
- Support model inference using the latest saved model.

---

## 🚀 Core Features

### 1. Streaming Data Ingestion

The application accepts incoming feature samples through HTTP requests.

- Receive new financial data points.
- Store incoming observations in SQL Server.
- Maintain feature values and target labels.
- Record timestamps for incoming data.
- Track whether individual samples are included in replay memory.

### 2. Experience Replay Memory Buffer

The central component of the Continual Learning Engine.

- Retain selected historical training examples.
- Combine previous examples with newly received observations.
- Reuse historical samples during incremental training.
- Help reduce the impact of catastrophic forgetting.

### 3. Incremental Model Training

The system uses PyTorch to update an existing neural network.

- Retrieve unlearned streaming records.
- Fetch previously retained replay samples.
- Combine new and historical training examples.
- Update neural network weights.
- Save the updated model checkpoint.

### 4. Background Training Execution

The FastAPI backend coordinates training operations through background processing.

- Trigger training through backend requests.
- Separate training operations from normal frontend interactions.
- Process incoming records during training workflows.

### 5. Model Checkpointing

The application saves updated neural network weights to disk.

- Maintain the latest trained model.
- Save model weights in `latest_cl_model.pt`.
- Store checkpoint-related metadata in SQL Server.
- Support subsequent inference using the latest checkpoint.

### 6. Model Inference

The application provides an inference workflow using the saved neural network.

- Load the latest available model weights.
- Accept input feature values.
- Generate model predictions.
- Display inference results through the application interface.

### 7. Interactive Dashboard

The React frontend provides a centralized interface for interacting with the Continual Learning Engine.

The dashboard includes:

- Stream data metrics.
- Experience Replay status.
- Incremental training triggers.
- Model inference testing.
- Application monitoring information.

---

## 🔄 How Experience Replay Works

Experience Replay is a technique used in Continual Learning to reduce forgetting by retaining selected examples from previous learning stages.

Instead of training the model only on newly received data, the system combines new observations with historical examples stored in a replay memory buffer.

### Example

Imagine a model that learns from financial data in two stages.

#### Stage 1: Historical Learning

The model receives its initial training observations.

```text
Historical Data
      |
      v
 Neural Network
      |
      v
Initial Model Weights
      |
      v
Select Historical Samples
      |
      v
Experience Replay Buffer
```

#### Stage 2: Learning New Data

New financial observations arrive through the application.

```text
        New Data Stream
               |
               v
       New Observations
               |
       +-------+--------+
       |                |
       v                v
New Training Data   Replay Memory
       |                |
       +--------+-------+
                |
                v
        Combined Dataset
                |
                v
         PyTorch Training
                |
                v
       Updated Model Weights
                |
                v
         Save Checkpoint
```

### Step-by-Step Process

1. **Stream Ingestion:** New feature samples are received through HTTP requests and stored in SQL Server.
2. **Record Selection:** The training process retrieves unlearned streaming records.
3. **Memory Retrieval:** Previously selected examples are retrieved from the replay buffer.
4. **Dataset Combination:** New observations and historical replay examples are combined.
5. **Incremental Training:** The PyTorch neural network updates its weights using the combined dataset.
6. **Memory Retention:** A subset of newly processed observations is selected for future replay.
7. **Checkpointing:** Updated model weights and model version metadata are saved.

This approach allows the model to revisit older patterns while learning from newly arriving observations.

---

## 🏗️ System Architecture

The application follows a modular architecture that separates frontend interaction, backend processing, database operations, and machine learning execution.

### Architecture Diagram

```text
                 +--------------------------------+
                 |        REACT FRONTEND          |
                 |                                |
                 |  Dashboard Metrics             |
                 |  Stream Data Ingestion         |
                 |  Training Trigger              |
                 |  Model Inference               |
                 +---------------+----------------+
                                 |
                        HTTP / JSON Requests
                             (Axios)
                                 |
                                 v
                 +--------------------------------+
                 |         FASTAPI BACKEND        |
                 |                                |
                 |  API Routes                    |
                 |  Request Validation            |
                 |  Background Processing         |
                 |  Training Coordination         |
                 +---------------+----------------+
                                 |
                    +------------+------------+
                    |                         |
                    v                         v
         +---------------------+   +-------------------------+
         |     SQL SERVER      |   |      PYTORCH CORE       |
         |                     |   |                         |
         |  data_stream        |   |  Neural Network         |
         |  model_versions     |   |  Experience Replay      |
         |                     |   |  Incremental Training   |
         |  Stream Records     |   |  Model Inference        |
         |  Replay Flags       |   |  Weight Checkpoint      |
         +---------------------+   +------------+------------+
                                                |
                                                v
                                      latest_cl_model.pt
```

### Architecture Components

| Component | Responsibility |
|---|---|
| React Frontend | Provides the dashboard, stream ingestion interface, training controls, and inference interface. |
| FastAPI Backend | Handles HTTP requests and coordinates application operations. |
| SQLAlchemy | Provides database interaction through ORM functionality. |
| pyodbc | Connects the Python backend to Microsoft SQL Server. |
| SQL Server | Stores streaming data, replay flags, and model version metadata. |
| PyTorch | Implements the neural network and incremental training process. |
| Replay Memory Buffer | Retains selected historical samples for future training. |
| Model Checkpoint | Stores the latest serialized model weights. |

### Architecture Flow Summary

- The **React frontend** communicates with FastAPI through HTTP requests using Axios.
- The **FastAPI backend** receives incoming data and manages application workflows.
- **SQLAlchemy and pyodbc** handle communication with Microsoft SQL Server.
- The **SQL Server database** stores streaming records and model version information.
- The **PyTorch core** performs neural network training and inference.
- The **Experience Replay Buffer** combines historical examples with newly received data.
- Updated neural network weights are saved to `latest_cl_model.pt`.

---

## ⚙️ Continual Learning Workflow

The complete application workflow can be divided into four major stages.

### Stage 1: Data Stream Ingestion

New financial observations are submitted through the frontend or HTTP API. Each observation contains feature values and its associated target label.

The incoming records are stored in:

```text
FINANCE.dbo.data_stream
```

The records include information such as:

- Feature values (`f1`, `f2`).
- Target labels.
- Timestamps.
- Replay memory flags.

### Stage 2: Experience Replay Retrieval

When training is triggered, the backend retrieves the required training samples.

The training dataset includes:

- Newly received, unlearned streaming records.
- Previously retained historical examples.

The system combines these records to construct the training dataset.

### Stage 3: Incremental Model Training

The PyTorch training component receives the combined dataset.

It then:

1. Prepares the input features and target labels.
2. Performs neural network training.
3. Updates the existing model parameters.
4. Retains selected new examples for future replay.

### Stage 4: Model Checkpointing

After the training process, the application saves the updated model weights.

The latest checkpoint is stored as:

```text
latest_cl_model.pt
```

Model version information is also recorded in:

```text
FINANCE.dbo.model_versions
```

This allows the application to maintain model-related metadata alongside the trained checkpoint.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.9+ | Backend programming language and ML workflow implementation |
| FastAPI | REST API development |
| Uvicorn | ASGI application server |
| PyTorch | Neural network training and inference |
| React | Frontend dashboard development |
| Tailwind CSS | Frontend styling |
| Axios | HTTP communication between frontend and backend |
| Microsoft SQL Server | Persistent database storage |
| SQLAlchemy | Database ORM |
| pyodbc | SQL Server database connectivity |
| Pydantic | Request and data validation |

### Core Machine Learning Concepts

- Continual Learning
- Catastrophic Forgetting
- Experience Replay
- Neural Network Training
- Incremental Learning
- Model Checkpointing
- Model Inference
- Streaming Data Processing

---

## 🗄️ Database Design

The application uses Microsoft SQL Server to maintain incoming data records and model version metadata.

The database currently includes two important tables.

### 1. `data_stream`

Stores incoming financial observations and replay memory information.

**Table:**

```text
FINANCE.dbo.data_stream
```

| Column | Description |
|---|---|
| `f1` | First input feature |
| `f2` | Second input feature |
| Target Label | Expected output associated with the observation |
| Timestamp | Time when the observation was recorded |
| `is_in_replay_buffer` | Indicates whether the record is retained in replay memory |

#### Replay Buffer Flag

The `is_in_replay_buffer` field identifies records selected for historical replay.

```text
is_in_replay_buffer = 1
```

A value of `1` indicates that the observation has been selected for replay memory.

This allows the training process to retrieve previously retained examples when preparing a new training dataset.

### 2. `model_versions`

Stores metadata associated with model checkpoints.

**Table:**

```text
FINANCE.dbo.model_versions
```

This table maintains model version information associated with training and checkpoint updates.

It helps the application track model-related records independently of the raw streaming data.

---

## 💾 Model Checkpointing

Model checkpointing allows the application to preserve the latest trained neural network weights.

The current model checkpoint is:

```text
latest_cl_model.pt
```

The checkpoint is updated after incremental training.

### Checkpoint Workflow

```text
     Incremental Training
             |
             v
      Updated Weights
             |
             v
     Save Model Checkpoint
             |
             v
     latest_cl_model.pt
             |
             v
      Load Latest Model
             |
             v
       Model Inference
```

The application uses the saved weights to support subsequent inference without requiring the model to be trained from scratch for every prediction.

---

## 📸 Application Screenshots

### 1. Continual Learning Dashboard

![Continual Learning Engine Dashboard](pic01.png)

*The application dashboard displays stream data metrics, Experience Replay status, incremental training controls, and model inference testing.*

### 2. Database Storage and Replay Tracking

![SQL Server Data Stream Table](pic02.png)

*The SQL Server `data_stream` table stores incoming feature records, target labels, timestamps, and replay buffer flags (`is_in_replay_buffer`).*

---

## 📥 Installation and Setup

Follow these steps to configure the application locally.

### Prerequisites

Make sure the following tools are installed:

| Requirement | Version |
|---|---|
| Python | 3.9+ |
| Node.js | 18+ |
| npm | Compatible with installed Node.js |
| Microsoft SQL Server | Installed and configured |
| ODBC Driver | Compatible with your SQL Server installation |

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/continual-learning-engine.git
cd continual-learning-engine
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd Backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install fastapi uvicorn sqlalchemy pyodbc torch pydantic
```

### 3. Database Configuration

Make sure Microsoft SQL Server is running and the required database and tables are configured.

The application uses the following database structure:

```text
FINANCE
 |
 +-- dbo.data_stream
 |
 +-- dbo.model_versions
```

Configure the SQL Server connection in the backend according to your local database setup.

Also ensure that the appropriate Microsoft ODBC Driver is installed for `pyodbc`.

### 4. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd Frontend
```

Install the frontend dependencies:

```bash
npm install
```

Install Axios:

```bash
npm install axios
```

---

## ▶️ Running the Application

### 1. Run the Backend

From the `Backend` directory:

```bash
uvicorn main:app --reload
```

The FastAPI backend will start on its default development port.

### 2. Run the Frontend

From the `Frontend` directory:

```bash
npm run dev
```

Open the local URL displayed by Vite in your terminal to access the application.

> **Note:** Update the frontend API base URL to match the backend address and port configured in your application.

---

## 📁 Project Structure

The application is divided into separate frontend and backend components.

```text
Continual-Learning-Engine/
│
├── Backend/
│   ├── main.py
│   ├── requirements.txt
│   ├── models/
│   ├── services/
│   ├── database/
│   └── ...
│
├── Frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── ...
│
├── latest_cl_model.pt
│
├── pic01.png
├── pic02.png
│
└── README.md
```

*This is a suggested organizational layout. Adjust the tree to match the actual files and directories in your repository.*

---

## 🧪 Technical Concepts Demonstrated

This project combines several important areas of software engineering and machine learning.

### 1. Continual Learning

Learning from incoming data over time without relying exclusively on a single fixed training dataset.

### 2. Catastrophic Forgetting

Understanding the challenge of losing previously learned patterns when a model is updated using new information.

### 3. Experience Replay

Retaining selected historical examples and combining them with new observations during training.

### 4. Multilayer Neural Networks

Using PyTorch to implement and optimize neural network parameters.

### 5. REST API Development

Using FastAPI to expose backend functionality through HTTP endpoints.

### 6. Database Integration

Using SQLAlchemy and pyodbc to connect the Python backend with Microsoft SQL Server.

### 7. Model Persistence

Saving trained model weights and maintaining model version metadata.

### 8. Frontend and Backend Integration

Connecting a React dashboard with a Python machine learning backend through HTTP requests.

---

## 🔮 Future Improvements

The system can be extended with additional Continual Learning and MLOps capabilities.

- **Advanced Replay Strategies:** Experiment with reservoir sampling, class-balanced replay, and other memory selection strategies.
- **Forgetting Measurement:** Track model performance on previously learned data before and after incremental updates.
- **Model Performance Dashboard:** Display accuracy, loss, and other evaluation metrics across training versions.
- **Training History:** Maintain a detailed history of incremental training sessions.
- **Model Version Management:** Support loading and comparing previous model checkpoints.
- **Automated Training Triggers:** Trigger training based on configurable data volume or time-based conditions.
- **Data Drift Detection:** Monitor incoming financial data for changes in feature distributions.
- **Replay Buffer Optimization:** Introduce configurable memory capacity and sample selection policies.
- **Training Monitoring:** Display training progress and status in the frontend.
- **Robust Background Processing:** Improve task scheduling, failure handling, and recovery for long-running training operations.
- **Model Evaluation:** Compare performance on historical and newly received data to measure learning and forgetting.
- **Experiment Tracking:** Maintain structured records of model configurations, datasets, and training results.

---

## 👨‍💻 About the Project

The **Continual Learning Engine** was developed to explore the practical implementation of Continual Learning and Experience Replay in a complete software application.

Unlike a traditional machine learning notebook that trains a model on a fixed dataset, this project combines:

- A streaming data pipeline.
- Persistent database storage.
- Incremental neural network training.
- Experience Replay Memory.
- Model checkpointing and inference.
- An interactive desktop dashboard.

The project demonstrates how machine learning concepts can be integrated into a full-stack application using Python, PyTorch, FastAPI, React, and Microsoft SQL Server.

---

<div align="center">

**Built with Python, PyTorch, FastAPI, React, and Microsoft SQL Server.**

*Learning continuously. Retaining knowledge. Adapting to new data.*

</div>
