# 🧠 Continual Learning Engine

### Incremental Neural Network Training with Experience Replay

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![SQL Server](https://img.shields.io/badge/Microsoft%20SQL%20Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)

**A Machine Learning System That Learns Continuously from Incoming Data While Retaining Previously Acquired Knowledge.**

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Proposed Solution](#-proposed-solution)
- [Project Objectives](#-project-objectives)
- [Core Features](#-core-features)
- [Experience Replay Mechanism](#-experience-replay-mechanism)
- [System Architecture](#️-system-architecture)
- [Continual Learning Workflow](#-continual-learning-workflow)
- [Technology Stack](#️-technology-stack)
- [Database Design](#️-database-design)
- [Model Checkpointing](#-model-checkpointing)
- [Application Screenshots](#️-application-screenshots)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#️-running-the-application)
- [Project Structure](#-project-structure)
- [Core Technical Concepts](#-core-technical-concepts)
- [Future Enhancements](#-future-enhancements)
- [Learning Outcomes](#-learning-outcomes)
- [Project Information](#-project-information)

---

## 📖 Overview

The **Continual Learning Engine** is a machine learning application designed to demonstrate how neural networks can continuously learn from incoming data without requiring complete retraining whenever new observations become available.

Traditional machine learning models are generally trained using fixed datasets. When new information arrives, updating a model using only recent observations can cause it to lose patterns learned during previous training stages.

This challenge is known as **Catastrophic Forgetting**.

To address this problem, the project implements an **Experience Replay Memory Buffer** using PyTorch. The system combines newly arriving observations with selected historical examples during incremental training.

This approach allows the neural network to learn new patterns while revisiting previously learned information, helping reduce the impact of catastrophic forgetting.

The application combines a React frontend, FastAPI backend, PyTorch-based learning pipeline, and Microsoft SQL Server database to provide an integrated continual learning environment.

### Project Highlights

- Continuous learning from incoming financial data.
- Incremental neural network training using PyTorch.
- Experience Replay Memory Buffer for retaining historical examples.
- Reduced impact of catastrophic forgetting.
- REST API-based financial data ingestion.
- Microsoft SQL Server integration.
- Automated model checkpointing.
- Model inference using saved neural network weights.
- Background training operations.
- Interactive React dashboard for monitoring the learning process.

### Project at a Glance

| Component | Technology / Implementation |
|---|---|
| Project Name | Continual Learning Engine |
| Category | Machine Learning / Continual Learning |
| Programming Language | Python 3.9+ |
| Deep Learning Framework | PyTorch |
| Backend Framework | FastAPI |
| Frontend Framework | React |
| Frontend Styling | Tailwind CSS |
| Database | Microsoft SQL Server |
| Database Interaction | SQLAlchemy |
| HTTP Client | Axios |
| Learning Technique | Experience Replay |
| Model Storage | PyTorch Checkpoint |
| Checkpoint File | `latest_cl_model.pt` |
| Application Domain | Financial Data Streams |

### How the System Works

The application follows a continuous learning pipeline:

1. Receives incoming financial observations through REST APIs.
2. Stores incoming records in Microsoft SQL Server.
3. Retrieves observations that have not yet been processed for training.
4. Selects historical examples from the Experience Replay Memory Buffer.
5. Combines new observations with historical samples.
6. Updates the existing neural network using PyTorch.
7. Maintains selected historical examples for future replay.
8. Saves updated model weights in a checkpoint.
9. Uses the latest saved model for inference.

**Main Goal:** Develop a machine learning system that adapts to continuously arriving data while reducing the loss of previously acquired knowledge.

---

## ⚠️ Problem Statement

### Understanding Catastrophic Forgetting

Catastrophic Forgetting is a major challenge in machine learning, particularly when neural networks need to learn new information over multiple training stages.

It occurs when a model learns new patterns but loses some of the knowledge acquired during previous training.

Consider a financial prediction model that initially learns patterns from historical financial observations.

Later, new financial data becomes available. If the model is updated using only the latest observations, it may become better at recognizing new patterns but worse at recognizing previously learned patterns.

This creates a problem for applications that need to adapt continuously.

### Traditional Training vs. Continual Learning

| Traditional Machine Learning | Continual Learning with Experience Replay |
|---|---|
| Usually works with a fixed training dataset. | Learns from continuously arriving data. |
| May require retraining when new data becomes available. | Updates an existing neural network incrementally. |
| Uses a predefined training dataset. | Combines new observations with selected historical examples. |
| May lose previously learned patterns when trained only on new data. | Replay helps reduce the impact of forgetting. |
| Commonly follows a fixed training process. | Supports repeated learning stages. |

### The Main Challenge

The system needs to solve two problems simultaneously:

- **Learning New Information:** Adapt the model to newly arriving financial observations.
- **Retaining Previous Knowledge:** Reduce the loss of patterns learned from historical observations.

The Continual Learning Engine addresses this challenge through Experience Replay.

---

## 💡 Proposed Solution

The project implements an Experience Replay-based learning approach that combines two types of training data.

### 1. Incoming Data

Newly received observations introduce information that the neural network needs to learn.

- Contains recently received financial observations.
- Introduces new patterns into the learning process.
- Helps the model adapt to incoming information.

### 2. Historical Replay Data

Selected historical observations are retained in a memory buffer and reused during subsequent training stages.

- Stores selected examples from previous learning stages.
- Helps preserve previously learned patterns.
- Allows the neural network to revisit historical information.

### 3. Combined Incremental Training

The system combines incoming observations and historical replay samples into a training dataset.

The existing neural network is then updated using PyTorch.

This approach helps the model adapt to new observations while retaining exposure to previously learned examples.

> **Important:** Experience Replay helps reduce catastrophic forgetting, but it does not guarantee that all previously learned knowledge will be preserved.

---

## 🎯 Project Objectives

The main objectives of the Continual Learning Engine are:

- Implement a practical Continual Learning workflow.
- Understand and address catastrophic forgetting.
- Develop an Experience Replay Memory Buffer.
- Receive incoming financial observations through REST APIs.
- Store streaming data in Microsoft SQL Server.
- Train neural networks incrementally using PyTorch.
- Retain selected historical examples for future training.
- Maintain model checkpoints and version metadata.
- Support model inference using saved model weights.
- Provide an interactive dashboard for monitoring the learning process.

---

## 🚀 Core Features

### 1. Streaming Data Ingestion

The application receives incoming financial observations through HTTP API requests.

**Key Capabilities:**

- Accept new financial data points.
- Store incoming observations in SQL Server.
- Maintain feature values and target labels.
- Record timestamps for incoming observations.
- Track processing information for training workflows.

### 2. Experience Replay Memory Buffer

<badge color="success">Core Learning Mechanism</badge>

The Experience Replay Memory Buffer is the central component of the Continual Learning Engine.

It retains selected historical examples so that the neural network can revisit previously learned information during future training.

**Key Capabilities:**

- Retain selected historical training examples.
- Retrieve previously stored observations.
- Combine historical samples with incoming data.
- Reuse previous examples during incremental training.
- Help reduce catastrophic forgetting.

### 3. Incremental Neural Network Training

The application uses PyTorch to update an existing neural network using newly received and historical observations.

**Training Process:**

1. Retrieve unprocessed streaming records.
2. Select historical examples from replay memory.
3. Prepare and combine the training data.
4. Update neural network parameters using PyTorch.
5. Save the updated model checkpoint.

### 4. Background Training Execution

The FastAPI backend coordinates training operations through background processing.

**Key Capabilities:**

- Trigger model training through backend requests.
- Coordinate incremental learning operations.
- Separate longer-running training tasks from normal frontend interactions.
- Process incoming records through the learning workflow.

### 5. Model Checkpointing

The application saves updated neural network weights to a checkpoint file.

**Key Capabilities:**

- Save the latest trained model.
- Maintain model weights in `latest_cl_model.pt`.
- Store checkpoint-related metadata in SQL Server.
- Reuse saved weights during subsequent training and inference.

### 6. Model Inference

The application provides an inference workflow using the latest saved neural network.

**Key Capabilities:**

- Load the latest available model weights.
- Accept input feature values.
- Generate model predictions.
- Display inference results through the frontend.

### 7. Interactive Dashboard

The React frontend provides a centralized interface for interacting with the Continual Learning Engine.

**Dashboard Functionality:**

- Monitor incoming data information.
- View Experience Replay status.
- Access incremental training controls.
- Test model inference.
- Review available application metrics.

---

## 🔄 Experience Replay Mechanism

Experience Replay is a technique used in Continual Learning to reduce forgetting by retaining selected examples from previous learning stages.

Instead of training the neural network exclusively on newly received data, the system combines new observations with historical examples stored in a replay memory buffer.

### Stage 1: Initial Learning

The neural network receives its initial historical observations and learns patterns from the available training data.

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

New financial observations arrive through the API and are stored in Microsoft SQL Server.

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

The application follows a modular architecture that separates frontend interactions, backend processing, database operations, and machine learning responsibilities.

The React frontend communicates with the FastAPI backend. The backend coordinates data ingestion, replay memory retrieval, model training, and inference.

### High-Level Architecture

```text
                  +----------------------+
                  |         User         |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  |    React Frontend    |
                  |                      |
                  |    Tailwind CSS      |
                  |    Dashboard         |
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

### Architecture Components

| Component | Responsibility |
|---|---|
| React Frontend | Provides the interactive dashboard and user interface. |
| FastAPI | Handles API requests and coordinates backend operations. |
| Data Ingestion | Receives incoming financial observations. |
| Training Service | Coordinates incremental neural network training. |
| Experience Replay | Stores and retrieves selected historical examples. |
| PyTorch Neural Network | Performs model training and inference. |
| SQL Server | Stores incoming observations and model-related metadata. |
| Model Checkpoint | Stores trained neural network weights for future use. |

### Architecture Benefits

- Modular separation of application responsibilities.
- Independent frontend and backend development.
- Centralized database management.
- Reusable machine learning components.
- Clear separation between training and inference operations.
- Easier maintenance and future improvements.

---

## 🔁 Continual Learning Workflow

The application follows a continuous learning cycle in which newly arriving observations are processed and used to update an existing neural network.

### Step-by-Step Workflow

1. **Data Ingestion:** New financial observations are submitted through the FastAPI endpoint.
2. **Data Storage:** Incoming observations are stored in Microsoft SQL Server.
3. **Data Retrieval:** The backend retrieves records that have not yet been processed for training.
4. **Replay Retrieval:** Historical samples are selected from the Experience Replay Memory Buffer.
5. **Data Preparation:** New and historical observations are prepared and combined.
6. **Model Training:** PyTorch updates the existing neural network.
7. **Memory Management:** Selected observations are retained for future replay.
8. **Checkpoint Saving:** Updated model weights are saved to `latest_cl_model.pt`.
9. **Inference:** The latest saved model generates predictions for new inputs.
10. **Dashboard Updates:** Training and inference information is presented through the React interface.

### Workflow Summary

| Stage | Operation |
|---|---|
| 1 | Receive incoming financial data |
| 2 | Store observations in SQL Server |
| 3 | Retrieve unprocessed records |
| 4 | Select historical replay samples |
| 5 | Prepare and combine training data |
| 6 | Update the neural network |
| 7 | Maintain replay memory |
| 8 | Save the model checkpoint |
| 9 | Generate predictions |
| 10 | Display application information |

---

## 🛠️ Technology Stack

The Continual Learning Engine combines frontend development, backend engineering, database management, and deep learning technologies.

### Backend and Machine Learning

| Technology | Category | Purpose |
|---|---|---|
| Python 3.9+ | Programming Language | Backend and machine learning development |
| PyTorch | Deep Learning Framework | Neural network training and inference |
| FastAPI | Backend Framework | REST API development |
| SQLAlchemy | ORM | Database interaction |
| Microsoft SQL Server | Database | Persistent application data storage |

### Frontend Development

| Technology | Category | Purpose |
|---|---|---|
| React | Frontend Framework | Interactive dashboard development |
| Tailwind CSS | CSS Framework | Responsive interface styling |
| Axios | HTTP Client | Communication with backend APIs |

### Core Technical Concepts

- Continual Learning
- Catastrophic Forgetting
- Experience Replay
- Incremental Neural Network Training
- Model Checkpointing
- Model Inference
- REST API Development
- Background Processing
- Database Management

---

## 🗄️ Database Design

Microsoft SQL Server is used as the persistent storage layer of the application.

It maintains incoming financial observations and model-related metadata required by the continual learning workflow.

### Main Database Tables

The implementation uses the following tables:

| Database Table | Purpose |
|---|---|
| `FINANCE.dbo.data_stream` | Stores incoming financial data observations. |
| `FINANCE.dbo.model_versions` | Stores model version and checkpoint-related metadata. |

### Database Responsibilities

| Data Category | Purpose |
|---|---|
| Streaming Data | Stores incoming financial observations. |
| Feature Values | Maintains input features used for training. |
| Target Labels | Stores corresponding training targets. |
| Processing Status | Helps identify records processed during training. |
| Model Metadata | Maintains information about saved model checkpoints. |

### Database Integration

SQLAlchemy is used for database interaction between the FastAPI backend and Microsoft SQL Server.

The database supports the application's data ingestion, retrieval, and model management workflows.

---

## 💾 Model Checkpointing

Model checkpointing allows the application to save trained neural network weights and reuse them in subsequent operations.

Instead of initializing a completely new model every time, the system can load an existing checkpoint and continue updating its parameters.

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

### Why Model Checkpointing Matters

- Preserves the latest model parameters.
- Avoids unnecessary initial training.
- Supports continued model updates.
- Allows the application to reuse trained weights.
- Maintains model information for future operations.

---

## 🖥️ Application Screenshots

The following sections can be used to demonstrate the application's interface and functionality.

### 1. Main Dashboard

![Dashboard](screenshots/dashboard.png)

### 2. Experience Replay

![Experience Replay](screenshots/experience-replay.png)

### 3. Model Training

![Model Training](screenshots/model-training.png)

### 4. Model Inference

![Model Inference](screenshots/model-inference.png)

*Replace these example image paths with actual screenshot locations in your repository.*

---

## 🚀 Installation and Setup

Follow these instructions to configure the Continual Learning Engine locally.

### Prerequisites

Make sure the following tools are installed:

- Python 3.9 or later
- Node.js and npm
- Microsoft SQL Server
- SQL Server Management Studio (SSMS)
- Git
- Visual Studio Code or another code editor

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

Create a Python virtual environment:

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
4. Configure the database connection used by the backend.
5. Ensure the required database tables are available.

### 4. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install the frontend dependencies:

```bash
npm install
```

---

## ▶️ Running the Application

The frontend and backend run as separate processes during local development.

### 1. Start the Backend

Navigate to the backend directory and activate the Python virtual environment.

Run the FastAPI application:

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

*This command assumes that the FastAPI application entry point is `main.py`. Adjust it according to your actual project structure.*

### 2. Start the Frontend

Open another terminal and navigate to the frontend directory.

Run:

```bash
npm run dev
```

The React development server will display its local URL in the terminal.

Open that URL in your browser to access the application.

*The actual commands and paths may vary depending on your project configuration.*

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

*Note: This structure is illustrative. Update the directories and filenames according to your actual repository.*

---

## 🧪 Core Technical Concepts

This project demonstrates several important concepts in machine learning and software engineering.

### 1. Continual Learning

Continual Learning allows machine learning models to learn from new information over multiple stages rather than relying exclusively on a fixed training dataset.

### 2. Catastrophic Forgetting

Catastrophic Forgetting occurs when a neural network loses previously learned information while learning new information.

### 3. Experience Replay

Experience Replay stores selected historical examples and reuses them during future training to help reduce forgetting.

### 4. Incremental Training

Incremental Training updates an existing model using newly available data instead of training a completely new model from scratch every time.

### 5. Neural Networks

Neural Networks are machine learning models that learn patterns from data through interconnected computational layers.

### 6. Model Checkpointing

Model Checkpointing saves trained model parameters so that the model can be loaded and reused in future operations.

### 7. Model Inference

Inference is the process of using a trained model to generate predictions from new input data.

### 8. REST APIs

REST APIs allow the frontend and backend to communicate through HTTP requests and responses.

### 9. Background Processing

Background processing allows longer-running operations, such as model training, to execute without blocking ordinary application interactions.

---

## 🔮 Future Enhancements

The Continual Learning Engine can be extended with additional features to improve learning performance, model management, and application monitoring.

### Machine Learning Improvements

- [ ] **Additional Learning Strategies:** Implement techniques such as Elastic Weight Consolidation (EWC).
- [ ] **Advanced Replay Sampling:** Introduce different strategies for selecting historical examples.
- [ ] **Configurable Memory Capacity:** Allow users to configure the replay buffer size.
- [ ] **Forgetting Evaluation:** Introduce metrics to measure catastrophic forgetting.
- [ ] **Model Performance Comparison:** Compare model performance before and after incremental training.
- [ ] **Multiple Data Streams:** Support additional data sources and prediction tasks.

### Model Management Improvements

- [ ] **Model Version History:** Track and restore previous model checkpoints.
- [ ] **Training History:** Maintain records of previous training operations.
- [ ] **Configurable Training:** Allow users to configure batch sizes and training parameters.
- [ ] **Training Job Management:** Improve background training status and execution management.
- [ ] **Model Evaluation:** Evaluate predictions using historical test datasets.

### Dashboard Improvements

- [ ] **Training Visualization:** Display training progress and performance metrics.
- [ ] **Performance Analytics:** Provide detailed model performance reports.
- [ ] **Replay Memory Monitoring:** Visualize the number of stored historical samples.
- [ ] **Model Comparison Dashboard:** Compare different model versions.
- [ ] **Improved Monitoring:** Display training and inference information in real time.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in multiple areas of machine learning and full-stack software development.

### Machine Learning and Deep Learning

- Understanding Continual Learning and catastrophic forgetting.
- Implementing Experience Replay for neural networks.
- Developing incremental training workflows using PyTorch.
- Understanding model training and inference.
- Working with saved model checkpoints.

### Backend Development

- Developing REST APIs using FastAPI.
- Managing incoming data through backend services.
- Implementing training and inference workflows.
- Working with background processing.
- Integrating machine learning models into backend applications.

### Database Management

- Working with Microsoft SQL Server.
- Integrating databases using SQLAlchemy.
- Managing incoming financial observations.
- Maintaining model-related metadata.

### Frontend Development

- Building interactive dashboards using React.
- Styling application interfaces with Tailwind CSS.
- Communicating with backend APIs using Axios.
- Displaying training and inference information.

### Software Engineering

- Designing modular application architecture.
- Integrating frontend and backend components.
- Organizing machine learning workflows.
- Understanding the challenges of production-oriented ML systems.

---

## 👨‍💻 Project Information

The **Continual Learning Engine** is a machine learning application developed to explore the challenges of continuously updating neural networks while reducing catastrophic forgetting.

By combining PyTorch, Experience Replay, FastAPI, React, and Microsoft SQL Server, the project demonstrates how machine learning techniques can be integrated into a practical software application.

The primary focus is to develop a system that can learn from incoming financial observations while retaining selected historical examples for future training.

### Project Details

| Detail | Description |
|---|---|
| Project Name | Continual Learning Engine |
| Category | Machine Learning / Continual Learning |
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Backend | FastAPI |
| Frontend | React |
| Styling | Tailwind CSS |
| Database | Microsoft SQL Server |
| Database Interaction | SQLAlchemy |
| HTTP Client | Axios |
| Learning Technique | Experience Replay |
| Model Checkpoint | `latest_cl_model.pt` |
| Application Domain | Financial Data Streams |

---

<div align="center">

### 🧠 Learn Continuously. Adapt Incrementally.

**Building Neural Networks That Learn from New Data Without Forgetting the Past.**

Built with Python, PyTorch, FastAPI, React, and Microsoft SQL Server.

</div>
