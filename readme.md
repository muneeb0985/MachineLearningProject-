# 🧠 Continual Learning Engine
### Incremental Neural Network Training with Experience Replay

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![SQL Server](https://img.shields.io/badge/Microsoft%20SQL%20Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)

**A Continual Learning System for Adapting Neural Networks to Incoming Data Streams.**

A machine learning application that updates an existing neural network using newly arriving financial data while retaining selected historical examples through an **Experience Replay Memory Buffer**.

**Built with PyTorch, FastAPI, React, and Microsoft SQL Server.**

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Proposed Solution](#-proposed-solution)
- [Project Objectives](#-project-objectives)
- [Core Features](#-core-features)
- [Experience Replay Mechanism](#-experience-replay-mechanism)
- [System Architecture](#-system-architecture)
- [Continual Learning Workflow](#-continual-learning-workflow)
- [Technology Stack](#-technology-stack)
- [Database Design](#-database-design)
- [Model Checkpointing](#-model-checkpointing)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#-running-the-application)
- [Project Structure](#-project-structure)
- [Technical Concepts](#-technical-concepts)
- [Future Enhancements](#-future-enhancements)
- [Learning Outcomes](#-learning-outcomes)
- [Project Information](#-project-information)

---

## 📖 Overview

The **Continual Learning Engine** is a machine learning application designed to demonstrate how neural networks can continuously learn from incoming data without requiring complete retraining whenever new observations become available.

Traditional machine learning models are commonly trained using fixed datasets. When new information arrives, updating a model using only recent observations can cause it to lose patterns learned during previous training stages.

This challenge is known as **Catastrophic Forgetting**.

To address this problem, the project implements an **Experience Replay Memory Buffer** using PyTorch.

Instead of training exclusively on newly received data, the system combines incoming observations with selected historical examples. This allows the neural network to revisit previously learned information while adapting to new patterns.

The application combines a React frontend, FastAPI backend, PyTorch-based learning pipeline, and Microsoft SQL Server database to provide an integrated continual learning workflow.

### Project Highlights

| Component | Implementation |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Backend Framework | FastAPI |
| Frontend Framework | React |
| Database | Microsoft SQL Server |
| Database Interaction | SQLAlchemy |
| Frontend Communication | Axios |
| Frontend Styling | Tailwind CSS |
| Learning Technique | Experience Replay |
| Model Storage | PyTorch Checkpoint |
| Checkpoint File | `latest_cl_model.pt` |
| Application Domain | Financial Data Streams |

### How It Works

The application follows a continuous learning pipeline:

1. Receives incoming financial observations through HTTP APIs.
2. Stores streaming records in Microsoft SQL Server.
3. Retrieves unprocessed observations for training.
4. Selects historical examples from the Experience Replay Memory Buffer.
5. Combines new and historical samples into a training dataset.
6. Updates the existing neural network using PyTorch.
7. Retains selected observations for future replay.
8. Saves updated model weights for subsequent inference.

**Main Goal:** Build a system that adapts to evolving data streams while reducing the impact of catastrophic forgetting.

---

## ⚠️ Problem Statement

### Understanding Catastrophic Forgetting

Catastrophic forgetting is a major challenge in machine learning.

It occurs when a neural network learns new information but loses some of the knowledge it acquired during previous training.

Consider a financial prediction model that initially learns patterns from historical observations.

Later, new financial data becomes available. If the model is updated using only the latest observations, it may become better at recognizing new patterns but worse at recognizing older ones.

This creates a challenge when a model needs to learn continuously.

### Traditional Training vs. Continual Learning

| Traditional Training | Continual Learning with Experience Replay |
|---|---|
| Usually works with a fixed training dataset. | Learns from continuously arriving data. |
| May require retraining when new data becomes available. | Updates an existing model incrementally. |
| Can require repeated access to historical data. | Retains selected historical examples in memory. |
| New training may overwrite previously learned patterns. | Replay helps reduce the impact of forgetting. |
| Usually follows a predefined training process. | Supports multiple learning stages. |

---

## 💡 Proposed Solution

The project uses **Experience Replay** to combine two types of training data.

### 1. New Data

- Contains recently received observations from the financial data stream.
- Introduces new patterns that the model needs to learn.
- Helps the model adapt to incoming information.

### 2. Replay Memory

- Contains selected historical training examples.
- Retains information from previous learning stages.
- Allows the model to revisit previously learned patterns.

The neural network trains using both datasets, helping it learn new information while maintaining knowledge from previous observations.

> **Important:** Experience Replay helps reduce catastrophic forgetting, but it does not guarantee that all previously learned knowledge will be preserved.

---

## 🎯 Project Objectives

The main objectives of the Continual Learning Engine are:

- Implement a practical Continual Learning workflow.
- Understand and address catastrophic forgetting.
- Develop an Experience Replay Memory Buffer.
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

**Capabilities:**

- Receive new financial data points.
- Store incoming observations in SQL Server.
- Maintain feature values and target labels.
- Record timestamps for incoming data.
- Track whether individual samples are included in replay memory.

### 2. Experience Replay Memory Buffer

<badge color="success">Core Learning Mechanism</badge>

The Experience Replay Memory Buffer is the central component of the Continual Learning Engine.

It helps the model retain previously learned information while processing new observations.

**Capabilities:**

- Retain selected historical training examples.
- Combine previous examples with newly received observations.
- Reuse historical samples during incremental training.
- Reduce the impact of catastrophic forgetting.

### 3. Incremental Model Training

The application uses PyTorch to update an existing neural network using new and historical observations.

**Training Process:**

1. Retrieve unlearned streaming records.
2. Fetch previously retained replay samples.
3. Prepare and combine the training data.
4. Update neural network parameters.
5. Save the updated model checkpoint.

### 4. Background Training Execution

The FastAPI backend coordinates training operations through background processing.

**Capabilities:**

- Trigger training through backend requests.
- Separate training operations from normal frontend interactions.
- Process incoming records during training workflows.

### 5. Model Checkpointing

The application saves updated neural network weights to disk.

**Capabilities:**

- Maintain the latest trained model.
- Save model weights in `latest_cl_model.pt`.
- Store checkpoint-related metadata in SQL Server.
- Support subsequent inference using the latest checkpoint.

### 6. Model Inference

The application provides an inference workflow using the saved neural network.

**Capabilities:**

- Load the latest available model weights.
- Accept input feature values.
- Generate model predictions.
- Display inference results through the application interface.

### 7. Interactive Dashboard

The React frontend provides a centralized interface for interacting with the Continual Learning Engine.

**Dashboard Functionality:**

- Streaming data metrics.
- Experience Replay status.
- Incremental training controls.
- Model inference testing.
- Application monitoring information.

---

## 🔄 Experience Replay Mechanism

Experience Replay is a technique used in Continual Learning to reduce forgetting by retaining selected examples from previous learning stages.

Instead of training the model only on newly received data, the system combines new observations with historical examples stored in a replay memory buffer.

### Stage 1: Initial Learning

The model receives its initial training observations and learns patterns from the historical dataset.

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

### Stage 2: New Data Arrival

New observations arrive through the application's API and are stored in SQL Server.

```text
       Incoming Data
              |
              v
            FastAPI
              |
              v
      Microsoft SQL Server
              |
              v
     Unprocessed Observations
```

### Stage 3: Replay Sample Selection

The system retrieves selected historical observations from the Experience Replay Memory Buffer.

```text
    Experience Replay Buffer
              |
              v
      Retrieve Old Samples
              |
              v
       Historical Examples
```

### Stage 4: Combined Training

New observations and historical replay samples are combined into a single training dataset.

```text
       New Observations
              |
              v
       Combined Dataset
              ^
              |
     Historical Replay Samples
              |
              v
       Incremental Training
```

### Stage 5: Model Update

The existing neural network is updated using the combined training dataset.

```text
       Combined Dataset
              |
              v
      PyTorch Neural Network
              |
              v
       Updated Model Weights
```

### Stage 6: Memory and Checkpoint Update

After training, the system maintains replay memory and saves the updated model checkpoint for future learning and inference.

```text
        Updated Model
              |
       +------+------+
       |             |
       v             v
   Save Model    Update Replay
   Checkpoint       Memory
       |             |
       v             v
   Latest Model  Future Replay
```

### Complete Experience Replay Cycle

```text
       Initial Historical Data
                |
                v
          Initial Training
                |
                v
            Initial Model
                |
                v
       Experience Replay Buffer
                |
                v
          Incoming New Data
                |
                v
             FastAPI API
                |
                v
             SQL Server
                |
                v
         Retrieve New Samples
                |
                v
      Retrieve Historical Samples
                |
                v
        Combine Both Datasets
                |
                v
       Incremental Model Training
                |
                v
            Updated Model
                |
          +-----+-----+
          |           |
          v           v
     Save Checkpoint  Update Memory
          |           |
          +-----+-----+
                |
                v
         Next Learning Cycle
```

**Key Idea:** The model does not learn only from the latest observations. It also revisits selected historical examples to help reduce catastrophic forgetting.

---

## 🏗️ System Architecture

The application follows a layered architecture that separates the frontend, backend, machine learning operations, and database responsibilities.

### High-Level Architecture

```text
                  +----------------------+
                  |         User         |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  |    React Frontend    |
                  |    Tailwind CSS      |
                  +----------+-----------+
                             |
                       HTTP Requests
                             |
                             v
                  +----------------------+
                  |       FastAPI        |
                  |     Backend API      |
                  +----------+-----------+
                             |
          +------------------+------------------+
          |                  |                  |
          v                  v                  v
   +--------------+  +--------------+  +--------------+
   | Data         |  | Training     |  | Inference    |
   | Ingestion    |  | Service      |  | Service      |
   +------+-------+  +------+-------+  +------+-------+
          |                  |                  |
          v                  v                  |
   +-----------------------------------+        |
   |          SQL Server               |        |
   |                                   |        |
   | Streaming Data                    |        |
   | Replay Memory Records             |        |
   | Model Metadata                    |        |
   +----------------+------------------+        |
                    |                           |
                    v                           |
           +-------------------+                |
           | Experience Replay |                |
           |   Memory Buffer   |                |
           +---------+---------+                |
                     |                          |
                     v                          |
           +-------------------+                |
           |  PyTorch Neural   |                |
           |     Network       |                |
           +---------+---------+                |
                     |                          |
                     v                          |
           +-------------------+                |
           | Model Checkpoint  |----------------+
           | latest_cl_model.pt|
           +-------------------+
```

### Architecture Explanation

| Component | Responsibility |
|---|---|
| React Frontend | Provides the interactive user interface. |
| FastAPI | Handles API requests and coordinates application services. |
| Data Ingestion | Receives and processes incoming observations. |
| Training Service | Coordinates incremental training operations. |
| Experience Replay | Stores and retrieves selected historical examples. |
| PyTorch Neural Network | Performs model training and inference. |
| SQL Server | Stores streaming data, replay records, and model metadata. |
| Model Checkpoint | Stores trained model weights for future use. |

---

## 🔁 Continual Learning Workflow

The application follows a continuous learning cycle.

### Step-by-Step Workflow

1. **Data Ingestion:** New financial observations are submitted through the API.
2. **Data Storage:** Incoming observations are stored in Microsoft SQL Server.
3. **Data Retrieval:** The backend retrieves records that have not yet been processed for training.
4. **Replay Retrieval:** Historical samples are selected from the Experience Replay Memory Buffer.
5. **Data Preparation:** New and historical samples are prepared and combined.
6. **Model Training:** PyTorch updates the existing neural network.
7. **Memory Management:** Selected observations are retained for future replay.
8. **Checkpoint Saving:** Updated model weights are saved to disk.
9. **Inference:** The latest saved model can generate predictions for new inputs.
10. **Dashboard Updates:** Training and inference information is displayed through the React interface.

### Workflow Summary

| Stage | Operation |
|---|---|
| 1 | Receive incoming data |
| 2 | Store observations |
| 3 | Retrieve unprocessed records |
| 4 | Select historical replay samples |
| 5 | Combine training data |
| 6 | Update neural network |
| 7 | Maintain replay memory |
| 8 | Save model checkpoint |
| 9 | Generate predictions |
| 10 | Display application metrics |

---

## 🛠️ Technology Stack

The application combines frontend, backend, database, and machine learning technologies.

| Technology | Category | Purpose |
|---|---|---|
| Python 3.9+ | Programming Language | Backend and machine learning development |
| PyTorch | Deep Learning | Neural network training and inference |
| FastAPI | Backend Framework | REST API development |
| React | Frontend Framework | Interactive dashboard |
| Microsoft SQL Server | Database | Persistent data storage |
| SQLAlchemy | ORM | Database communication |
| Axios | HTTP Client | Frontend API communication |
| Tailwind CSS | CSS Framework | Frontend styling |

### Core Technical Concepts

- Continual Learning
- Catastrophic Forgetting
- Experience Replay
- Incremental Training
- Neural Networks
- Model Checkpointing
- REST API Development
- Background Processing
- Database Management
- Model Inference

---

## 🗄️ Database Design

Microsoft SQL Server is used as the persistent storage layer of the application.

It maintains incoming financial observations, replay memory records, and model-related metadata.

### Main Database Tables

The implementation uses the following database tables:

| Table | Purpose |
|---|---|
| `FINANCE.dbo.data_stream` | Stores incoming financial data observations. |
| `FINANCE.dbo.model_versions` | Stores model version and checkpoint-related metadata. |

### Database Responsibilities

| Data Category | Purpose |
|---|---|
| Streaming Data | Stores incoming financial observations. |
| Feature Values | Maintains input features used for training. |
| Target Labels | Stores corresponding training targets. |
| Replay Memory | Tracks selected historical training examples. |
| Processing Status | Helps identify records processed during training. |
| Model Metadata | Maintains information about saved model checkpoints. |

### Database Interaction

SQLAlchemy is used for database interaction between the FastAPI backend and Microsoft SQL Server.

The database supports the application's data ingestion, retrieval, and model management workflows.

---

## 💾 Model Checkpointing

Model checkpointing allows the application to save trained neural network weights and reuse them in subsequent operations.

Instead of starting training from scratch every time, the system can load an existing model checkpoint and continue updating its parameters.

### Checkpoint Workflow

```text
      Incremental Training
               |
               v
         Updated Weights
               |
               v
        Save Checkpoint
               |
               v
      latest_cl_model.pt
               |
         +-----+-----+
         |           |
         v           v
      Load Model  Store Metadata
         |
         v
       Inference
```

### Checkpoint Details

| Item | Description |
|---|---|
| File Name | `latest_cl_model.pt` |
| Framework | PyTorch |
| Storage | Local filesystem |
| Purpose | Store trained neural network weights |
| Usage | Subsequent training and inference |

### Why Checkpointing Matters

- Avoids unnecessary initial training.
- Preserves the latest model parameters.
- Supports continued model updates.
- Allows the application to reuse trained weights.
- Separates model storage from database records.

---

## 🖥️ Application Screenshots

Add actual application screenshots to demonstrate the interface and functionality.

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Experience Replay

![Experience Replay](screenshots/experience-replay.png)

### Model Training

![Model Training](screenshots/model-training.png)

### Model Inference

![Model Inference](screenshots/model-inference.png)

*Replace these example image paths with the actual screenshot locations in your repository.*

---

## 🚀 Installation and Setup

Follow these steps to set up the Continual Learning Engine locally.

### Prerequisites

Make sure the following tools are installed:

- Python 3.9 or later
- Node.js and npm
- Microsoft SQL Server
- SQL Server Management Studio (SSMS)
- Git

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

Navigate to the project directory:

```bash
cd Continual-Learning-Engine
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment.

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
pip install -r requirements.txt
```

### 3. Database Setup

1. Open Microsoft SQL Server Management Studio.
2. Connect to your SQL Server instance.
3. Create or configure the application database.
4. Configure the backend database connection.
5. Ensure the required database tables are available.

### 4. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install frontend dependencies:

```bash
npm install
```

---

## ▶️ Running the Application

The frontend and backend run separately during local development.

### 1. Start the Backend

Navigate to the backend directory and activate the virtual environment.

Run FastAPI:

```bash
uvicorn main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

FastAPI interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

*The command assumes your FastAPI application entry point is `main.py`. Adjust it according to your actual project structure.*

### 2. Start the Frontend

Open another terminal and navigate to the frontend directory.

Run:

```bash
npm run dev
```

The React development server will display its local URL in the terminal.

Open that URL in your browser to access the application.

*Actual paths and scripts depend on your project configuration.*

---

## 📂 Project Structure

The following is an illustrative structure showing how the application components can be organized.

```text
Continual-Learning-Engine/
│
├── backend/
│   ├── main.py
│   │
│   ├── api/
│   │   └── ...
│   │
│   ├── models/
│   │   └── ...
│   │
│   ├── services/
│   │   ├── data_ingestion.py
│   │   ├── training_service.py
│   │   ├── replay_memory.py
│   │   └── inference_service.py
│   │
│   ├── database/
│   │   └── ...
│   │
│   ├── checkpoints/
│   │   └── latest_cl_model.pt
│   │
│   ├── requirements.txt
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── ...
│   │
│   ├── package.json
│   └── ...
│
├── screenshots/
│   ├── dashboard.png
│   ├── experience-replay.png
│   ├── model-training.png
│   └── model-inference.png
│
├── README.md
└── ...
```

*Note: This structure is provided as a reference. Actual filenames and directories may differ.*

---

## 🧪 Technical Concepts

This project demonstrates important concepts in machine learning and software engineering.

### 1. Continual Learning

Continual Learning allows machine learning models to learn from new information over multiple stages instead of relying only on a fixed training dataset.

### 2. Catastrophic Forgetting

Catastrophic Forgetting occurs when a model loses previously learned information while learning new information.

### 3. Experience Replay

Experience Replay stores selected historical examples and reuses them during future training to help reduce forgetting.

### 4. Incremental Training

Incremental Training updates an existing model using newly available data instead of always training a completely new model.

### 5. Model Checkpointing

Model Checkpointing saves model parameters so that trained models can be loaded and reused later.

### 6. Model Inference

Inference is the process of using a trained model to generate predictions from new input data.

### 7. REST API

REST APIs allow the frontend and backend to communicate through HTTP requests and responses.

### 8. Background Processing

Background processing allows longer-running operations, such as model training, to execute without blocking ordinary application interactions.

---

## 🔮 Future Enhancements

The Continual Learning Engine can be extended with additional functionality.

Potential improvements include:

- [ ] **Additional Learning Strategies:** Implement methods such as Elastic Weight Consolidation (EWC).
- [ ] **Advanced Replay Sampling:** Introduce multiple strategies for selecting historical examples.
- [ ] **Configurable Memory Capacity:** Allow users to configure replay buffer size.
- [ ] **Performance Comparison:** Compare model performance before and after incremental training.
- [ ] **Forgetting Evaluation:** Add metrics to measure catastrophic forgetting.
- [ ] **Model Version History:** Track and restore previous model checkpoints.
- [ ] **Training Visualization:** Display training history and performance metrics.
- [ ] **Configurable Training:** Allow users to configure batch sizes and training parameters.
- [ ] **Training Job Management:** Improve background training status and execution management.
- [ ] **Multiple Data Streams:** Support additional data sources and prediction tasks.
- [ ] **Model Evaluation:** Evaluate predictions using historical test datasets.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding Continual Learning and catastrophic forgetting.
- Implementing Experience Replay for neural networks.
- Developing incremental training workflows using PyTorch.
- Building REST APIs with FastAPI.
- Managing incoming data streams.
- Working with Microsoft SQL Server and SQLAlchemy.
- Integrating frontend and backend applications.
- Saving and loading PyTorch model checkpoints.
- Implementing model inference workflows.
- Understanding how machine learning systems can adapt to evolving data.

---

## 👨‍💻 Project Information

**Continual Learning Engine** is a machine learning application developed to explore the challenges of continuously updating neural networks while reducing catastrophic forgetting.

The project combines deep learning, backend development, database management, and frontend development into a single application.

It demonstrates how Experience Replay can be integrated into a practical machine learning workflow to support learning from incoming data.

### Project Details

| Detail | Description |
|---|---|
| Project Name | Continual Learning Engine |
| Category | Machine Learning / Continual Learning |
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Backend | FastAPI |
| Frontend | React |
| Database | Microsoft SQL Server |
| Database Interaction | SQLAlchemy |
| Learning Technique | Experience Replay |
| Model Checkpoint | `latest_cl_model.pt` |

---

<div align="center">

**Built with Python, PyTorch, FastAPI, React, and Microsoft SQL Server.**

*Learning Continuously. Adapting Incrementally. Reducing Catastrophic Forgetting.*

</div>
