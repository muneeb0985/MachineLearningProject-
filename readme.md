# 🧠 Continual Learning Engine

### Incremental Neural Network Training | Experience Replay | Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/SQL_Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white" alt="SQL Server">
  <img src="https://img.shields.io/badge/Tailwind_CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind CSS">
</p>

<p align="center">
  <strong>Continuous Learning • Experience Replay • Incremental Training • Model Checkpointing</strong>
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Proposed Solution](#-proposed-solution)
- [Key Features](#-key-features)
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
- [Project Objectives](#-project-objectives)
- [Learning Outcomes](#-learning-outcomes)
- [Future Enhancements](#-future-enhancements)
- [Project Information](#-project-information)

---

## 📖 Overview

The **Continual Learning Engine** is an AI-powered machine learning application designed to demonstrate how neural networks can continuously learn from incoming data without requiring complete retraining whenever new observations become available.

Traditional machine learning models are generally trained using fixed datasets. However, when a model is trained only on new information, it may lose some of the knowledge acquired during previous training. This problem is known as **Catastrophic Forgetting**.

To address this challenge, the project implements an **Experience Replay mechanism** using PyTorch.

The system maintains selected historical observations in a replay memory buffer. During incremental training, these historical examples are combined with newly arriving financial data. This allows the existing neural network to learn new patterns while revisiting previously learned examples.

The application combines deep learning, backend development, database management, and frontend technologies to create an integrated continual learning system.

### ✨ Key Highlights

- 🧠 Learn from continuously arriving financial observations.
- 🔄 Perform incremental neural network training using PyTorch.
- ♻️ Maintain an Experience Replay Memory Buffer.
- 🛡️ Reduce the impact of catastrophic forgetting.
- 📡 Receive financial data through REST APIs.
- 🗄️ Store financial observations in Microsoft SQL Server.
- 💾 Save trained model weights using checkpointing.
- 🎯 Generate predictions using saved model parameters.
- ⚙️ Coordinate background training operations.
- 📊 Monitor application operations through a React dashboard.

### Project Overview

| Component | Implementation |
|---|---|
| Project Name | Continual Learning Engine |
| Category | AI / Machine Learning |
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Backend | FastAPI |
| Frontend | React |
| Styling | Tailwind CSS |
| Database | Microsoft SQL Server |
| Database Interaction | SQLAlchemy |
| HTTP Client | Axios |
| Learning Technique | Experience Replay |
| Model Storage | PyTorch Checkpoint |
| Checkpoint File | `latest_cl_model.pt` |
| Application Domain | Financial Data Streams |

---

## ⚠️ Problem Statement

### Understanding Catastrophic Forgetting

Catastrophic Forgetting occurs when a neural network learns new information but loses some of the knowledge it acquired during previous training.

Consider a financial prediction model trained using historical financial observations.

Initially, the model learns patterns from the available historical dataset. Later, new financial observations arrive, and the model needs to adapt to these changes.

If the model is trained only on the latest observations, it may learn new patterns but perform worse on previously learned patterns.

This creates a major challenge for machine learning systems that need to learn continuously.

### Traditional Machine Learning vs. Continual Learning

| Traditional Machine Learning | Continual Learning |
|---|---|
| Usually trains on fixed datasets. | Learns from continuously arriving data. |
| May require retraining when new data arrives. | Updates an existing model incrementally. |
| Primarily uses predefined training examples. | Can combine new and historical examples. |
| May experience forgetting when trained only on new data. | Uses techniques such as replay to help reduce forgetting. |
| Follows a relatively fixed training process. | Supports repeated learning stages. |

### Main Challenges

The system needs to achieve two important objectives:

1. **Learn New Information:** Adapt the neural network to newly arriving financial observations.
2. **Retain Previous Knowledge:** Revisit historical examples to reduce the loss of previously learned patterns.

The Continual Learning Engine addresses these challenges using Experience Replay.

---

## 💡 Proposed Solution

The project implements an Experience Replay-based learning approach that combines incoming observations with selected historical examples.

The solution consists of three main stages.

### 1. Incoming Data

New financial observations provide information that the neural network needs to learn.

- Receive new observations through REST APIs.
- Store incoming records in SQL Server.
- Make new observations available for training.

### 2. Historical Replay Data

The Experience Replay Memory Buffer retains selected observations from previous training stages.

- Maintain selected historical examples.
- Retrieve previously stored observations.
- Reuse historical information during future training.

### 3. Incremental Model Training

The system combines new observations and historical replay samples into a training dataset.

The existing neural network is then updated using PyTorch rather than being completely reinitialized.

**Important:** Experience Replay helps reduce catastrophic forgetting, but it does not guarantee that all previously acquired knowledge will be preserved.

---

## 🚀 Key Features

### 1. Streaming Data Ingestion

The application receives incoming financial observations through HTTP API requests.

**Capabilities:**

- Accept new financial data points.
- Store incoming observations in SQL Server.
- Maintain feature values and target labels.
- Track incoming records for training operations.

### 2. Experience Replay Memory Buffer

This is the central learning mechanism of the application.

The replay buffer retains selected historical observations so that the neural network can revisit previously learned information.

**Capabilities:**

- Retain historical training examples.
- Retrieve selected previous observations.
- Combine historical samples with new data.
- Reuse previous examples during incremental training.

### 3. Incremental Neural Network Training

The system uses PyTorch to update an existing neural network using newly received and historical observations.

**Training Process:**

1. Retrieve unprocessed streaming records.
2. Select historical examples from replay memory.
3. Prepare and combine both datasets.
4. Update neural network parameters using PyTorch.
5. Save the updated model checkpoint.

### 4. Background Training Execution

FastAPI coordinates training operations through background processing.

- Trigger model training through backend requests.
- Execute longer-running training operations separately from normal interactions.
- Coordinate incremental learning operations.

### 5. Model Checkpointing

The application saves updated neural network weights for future training and inference.

- Save the latest trained model.
- Maintain weights in `latest_cl_model.pt`.
- Store checkpoint-related metadata in SQL Server.
- Reuse saved weights during subsequent operations.

### 6. Model Inference

The application provides an inference workflow using the latest saved neural network.

- Load the latest available model weights.
- Accept input feature values.
- Generate predictions.
- Display inference results through the frontend.

### 7. Interactive Dashboard

The React frontend provides a centralized interface for interacting with the learning engine.

- Monitor incoming financial observations.
- View Experience Replay information.
- Access incremental training controls.
- Test model inference.
- Review available application metrics.

---

## 🔄 Experience Replay Mechanism

Experience Replay is a continual learning technique that helps reduce catastrophic forgetting by retaining selected examples from previous learning stages.

Instead of training exclusively on newly received observations, the system combines new data with historical examples stored in a replay memory buffer.

### How Experience Replay Works

**Stage 1: Initial Learning**

The neural network learns from the initial historical observations. Selected examples are retained for future replay.

```text
       Historical Data
              |
              v
       Neural Network
              |
              v
         Initial Model
              |
              v
     Select Historical Samples
              |
              v
    Experience Replay Buffer
```

**Stage 2: New Data Arrival**

New financial observations arrive through the API and are stored in SQL Server.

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

**Stage 3: Historical Sample Retrieval**

The system retrieves selected historical examples from the replay buffer.

```text
    Experience Replay Buffer
              |
              v
      Retrieve Old Samples
              |
              v
       Historical Examples
```

**Stage 4: Combined Training**

New observations and historical replay samples are combined into a training dataset.

```text
       New Observations
              |
              v
       Combined Dataset
              ^
              |
    Historical Replay Samples
```

**Stage 5: Model Update**

The existing neural network learns from the combined dataset.

```text
       Combined Dataset
              |
              v
     PyTorch Neural Network
              |
              v
      Updated Model Weights
```

**Stage 6: Memory and Checkpoint Update**

After training, the system saves updated weights and maintains historical replay samples for future learning.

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

### Complete Learning Cycle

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
              FastAPI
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
          +----+----+
          |         |
          v         v
      Save Model  Update Memory
      Checkpoint
          |         |
          +----+----+
               |
               v
        Next Learning Cycle
```

**Key Idea:** The model does not learn exclusively from the latest observations. It also revisits selected historical examples to help retain previously acquired knowledge.

---

## 🏗️ System Architecture

The application follows a modular architecture that separates frontend interactions, backend processing, database operations, and machine learning responsibilities.

The React frontend communicates with the FastAPI backend, which coordinates data ingestion, replay memory retrieval, model training, and inference.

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
         +---------------+---------------+
         |               |               |
         v               v               v
   +-----------+   +-----------+   +-----------+
   |   Data    |   | Training  |   | Inference |
   | Ingestion |   |  Service  |   |  Service  |
   +-----+-----+   +-----+-----+   +-----+-----+
         |               |               |
         v               v               |
   +--------------------------------+     |
   |       Microsoft SQL Server     |     |
   |                                |     |
   |       Streaming Data           |     |
   |       Model Metadata           |     |
   +----------------+---------------+     |
                    |                     |
                    v                     |
            +----------------+            |
            | Experience     |            |
            | Replay Buffer  |            |
            +--------+-------+            |
                     |                    |
                     v                    |
            +----------------+            |
            | PyTorch Neural |            |
            | Network        |            |
            +--------+-------+            |
                     |                    |
                     v                    |
            +----------------+            |
            | Model Checkpoint|<-----------+
            | latest_cl_model.pt
            +----------------+
```

### Architecture Components

| Component | Responsibility |
|---|---|
| React Frontend | Provides the interactive dashboard. |
| FastAPI | Handles API requests and coordinates backend operations. |
| Data Ingestion | Receives incoming financial observations. |
| Training Service | Coordinates incremental neural network training. |
| Experience Replay | Stores and retrieves selected historical examples. |
| PyTorch Neural Network | Performs model training and inference. |
| SQL Server | Stores incoming observations and model metadata. |
| Model Checkpoint | Stores trained neural network weights. |

### Architecture Benefits

- Modular separation of responsibilities.
- Independent frontend and backend development.
- Centralized database management.
- Reusable machine learning components.
- Separation between training and inference operations.
- Easier maintenance and future improvements.

---

## 🔁 Continual Learning Workflow

The application follows a continuous learning cycle in which incoming financial observations are processed and used to update an existing neural network.

### Step-by-Step Workflow

| Step | Operation | Description |
|---|---|---|
| 1 | Data Ingestion | Receive new financial observations through FastAPI. |
| 2 | Data Storage | Store incoming records in SQL Server. |
| 3 | Data Retrieval | Retrieve unprocessed records for training. |
| 4 | Replay Retrieval | Select historical samples from replay memory. |
| 5 | Data Preparation | Prepare and combine new and historical observations. |
| 6 | Model Training | Update the existing neural network using PyTorch. |
| 7 | Memory Management | Retain selected observations for future replay. |
| 8 | Checkpoint Saving | Save updated model weights. |
| 9 | Inference | Generate predictions using the latest model. |
| 10 | Dashboard Updates | Display relevant application information. |

---

## 🛠️ Technology Stack

The project combines frontend development, backend engineering, database management, and deep learning technologies.

### Backend and Machine Learning

| Technology | Purpose |
|---|---|
| Python | Backend and machine learning development. |
| PyTorch | Neural network training and inference. |
| FastAPI | REST API development. |
| SQLAlchemy | Database interaction. |
| Microsoft SQL Server | Persistent data storage. |

### Frontend Development

| Technology | Purpose |
|---|---|
| React | Interactive dashboard development. |
| Tailwind CSS | Responsive interface styling. |
| Axios | Frontend-to-backend HTTP communication. |

### Core Technical Areas

- Continual Learning
- Catastrophic Forgetting
- Experience Replay
- Incremental Neural Network Training
- Deep Learning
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

| Database Table | Purpose |
|---|---|
| `FINANCE.dbo.data_stream` | Stores incoming financial observations. |
| `FINANCE.dbo.model_versions` | Stores model version and checkpoint-related metadata. |

### Database Responsibilities

| Data Category | Description |
|---|---|
| Streaming Data | Stores incoming financial observations. |
| Feature Values | Maintains input features used for training. |
| Target Labels | Stores corresponding training targets. |
| Processing Status | Helps identify records processed during training. |
| Model Metadata | Maintains information about saved checkpoints. |

### Database Integration

SQLAlchemy is used to connect the FastAPI backend with Microsoft SQL Server.

The database supports:

- Incoming data storage.
- Training data retrieval.
- Record processing management.
- Model version metadata.
- Checkpoint-related information.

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
| Storage | Local Filesystem |
| Purpose | Store trained neural network weights |
| Usage | Subsequent training and inference |

### Why Checkpointing Matters

- Preserves the latest trained model parameters.
- Avoids unnecessary initial training.
- Supports continued model updates.
- Allows reuse of trained weights.
- Maintains model information for future operations.

---

## 🖥️ Application Screenshots

The following sections demonstrate the application's interface and major functionalities.

### 1. Main Dashboard

![Main Dashboard](screenshots/dashboard.png)

### 2. Experience Replay

![Experience Replay](screenshots/experience-replay.png)

### 3. Model Training

![Model Training](screenshots/model-training.png)

### 4. Model Inference

![Model Inference](screenshots/model-inference.png)

> Replace these paths with the actual screenshot filenames and locations in your repository.

---

## 🚀 Installation and Setup

Follow these steps to configure the Continual Learning Engine locally.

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
git clone YOUR_REPOSITORY_URL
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
pip install -r requirements.txt
```

### 3. Database Setup

1. Open Microsoft SQL Server Management Studio.
2. Connect to your SQL Server instance.
3. Create or configure the application database.
4. Configure the database connection used by the backend.
5. Ensure the required application tables are available.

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

The frontend and backend run as separate processes during local development.

### 1. Start the Backend

Navigate to the backend directory and activate the virtual environment.

Run the FastAPI application:

```bash
uvicorn main:app --reload
```

**Backend URL:**

```text
http://127.0.0.1:8000
```

**FastAPI Interactive Documentation:**

```text
http://127.0.0.1:8000/docs
```

> This command assumes the FastAPI application entry point is `main.py`. Adjust it according to your actual project structure.

### 2. Start the Frontend

Open another terminal and navigate to the frontend directory.

Run:

```bash
npm run dev
```

The React development server will display its local URL in the terminal.

Open that URL in your browser to access the application.

---

## 📂 Project Structure

The following is an illustrative structure representing the major application components.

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
└── README.md
```

> **Note:** This structure is illustrative. Update the directories and filenames according to your actual repository.

---

## 🧪 Core Technical Concepts

This project demonstrates several important concepts in machine learning and software engineering.

| Concept | Explanation |
|---|---|
| Continual Learning | Enables models to learn from new information across multiple training stages. |
| Catastrophic Forgetting | Occurs when a model loses previously acquired knowledge while learning new information. |
| Experience Replay | Stores selected historical examples and reuses them during future training. |
| Incremental Training | Updates an existing model using newly available observations. |
| Neural Networks | Computational models that learn patterns through interconnected layers. |
| Model Checkpointing | Saves trained model parameters for future use. |
| Model Inference | Uses a trained model to generate predictions. |
| REST APIs | Enable communication between frontend and backend through HTTP. |
| Background Processing | Executes longer-running operations separately from regular application interactions. |

---

## 🎯 Project Objectives

- Develop a machine learning application that supports continuous learning.
- Understand and address the challenge of catastrophic forgetting.
- Implement Experience Replay using PyTorch.
- Process continuously arriving financial observations.
- Update an existing neural network using incremental training.
- Integrate machine learning functionality with FastAPI.
- Manage financial data using Microsoft SQL Server.
- Develop an interactive dashboard using React.
- Understand model checkpointing and inference.

---

## 📚 Learning Outcomes

Developing this project provided practical experience across multiple areas of machine learning and full-stack software development.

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
- Styling interfaces with Tailwind CSS.
- Communicating with backend APIs using Axios.
- Displaying training and inference information.

### Software Engineering

- Designing modular application architecture.
- Integrating frontend and backend components.
- Organizing machine learning workflows.
- Understanding the challenges of production-oriented ML systems.

---

## 🔮 Future Enhancements

The Continual Learning Engine can be extended with additional capabilities to improve learning performance, model management, and application monitoring.

### Machine Learning Improvements

- [ ] **Elastic Weight Consolidation (EWC):** Implement additional continual learning strategies.
- [ ] **Advanced Replay Sampling:** Introduce different historical sample selection strategies.
- [ ] **Configurable Memory Capacity:** Allow users to configure replay buffer size.
- [ ] **Forgetting Evaluation:** Introduce metrics to measure catastrophic forgetting.
- [ ] **Model Performance Comparison:** Compare performance before and after incremental training.
- [ ] **Multiple Data Streams:** Support additional data sources and prediction tasks.

### Model Management

- [ ] **Model Version History:** Track and restore previous model checkpoints.
- [ ] **Training History:** Maintain records of previous training operations.
- [ ] **Configurable Training:** Allow configuration of batch sizes and training parameters.
- [ ] **Training Job Management:** Improve background training status and execution management.
- [ ] **Model Evaluation:** Evaluate predictions using historical test datasets.

### Dashboard Improvements

- [ ] **Training Visualization:** Display training progress and performance metrics.
- [ ] **Performance Analytics:** Provide detailed model performance reports.
- [ ] **Replay Memory Monitoring:** Visualize the number of stored historical samples.
- [ ] **Model Comparison Dashboard:** Compare different model versions.
- [ ] **Real-Time Monitoring:** Display training and inference information in real time.

---

## 👨‍💻 Project Information

The **Continual Learning Engine** is a machine learning application developed to explore how neural networks can continuously adapt to incoming data while reducing catastrophic forgetting.

By combining PyTorch, Experience Replay, FastAPI, React, and Microsoft SQL Server, the project demonstrates the integration of continual learning techniques into a full-stack software application.

### Project Details

| Detail | Description |
|---|---|
| Project Name | Continual Learning Engine |
| Category | AI / Machine Learning |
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

<p align="center">
  <strong>🧠 Learn Continuously. Adapt Incrementally.</strong>
</p>

<p align="center">
  Building Neural Networks That Learn from New Data Without Forgetting the Past.
</p>

<p align="center">
  <strong>Built with Python, PyTorch, FastAPI, React, and Microsoft SQL Server.</strong>
</p>
