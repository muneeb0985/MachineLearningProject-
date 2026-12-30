# 🧠 Continual Learning Engine

### Incremental Neural Network Training · Experience Replay · Deep Learning

```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+">`{=html}
`<img src="https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">`{=html}
`<img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">`{=html}
`<img src="https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React">`{=html}
`<img src="https://img.shields.io/badge/SQL_Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white" alt="Microsoft SQL Server">`{=html}
`<img src="https://img.shields.io/badge/Tailwind_CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind CSS">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<strong>`{=html}Continual Learning · Experience Replay · Incremental
Training · Model Checkpointing`</strong>`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## 📑 Table of Contents

-   [Overview](#-overview)
-   [Problem Statement](#-problem-statement)
-   [Proposed Solution](#-proposed-solution)
-   [Key Features](#-key-features)
-   [How Experience Replay Works](#-how-experience-replay-works)
-   [System Architecture](#-system-architecture)
-   [Continual Learning Workflow](#-continual-learning-workflow)
-   [Technology Stack](#-technology-stack)
-   [Database Design](#-database-design)
-   [Model Checkpointing](#-model-checkpointing)
-   [Application Screenshots](#-application-screenshots)
-   [Installation and Setup](#-installation-and-setup)
-   [Running the Application](#-running-the-application)
-   [Project Structure](#-project-structure)
-   [Core Technical Concepts](#-core-technical-concepts)
-   [Project Objectives](#-project-objectives)
-   [Learning Outcomes](#-learning-outcomes)
-   [Future Enhancements](#-future-enhancements)
-   [Project Information](#-project-information)

------------------------------------------------------------------------

## 📖 Overview

The **Continual Learning Engine** is a full-stack machine learning
application that demonstrates how a neural network can learn from new
data over multiple training stages without being initialized and trained
from scratch every time new observations arrive.

Traditional machine learning workflows often use a fixed training
dataset. When a model is updated using only new observations, it may
lose patterns learned from earlier data. This problem is known as
**catastrophic forgetting**.

This project explores **Experience Replay** as a way to reduce
catastrophic forgetting. It keeps selected historical examples in a
replay memory buffer and combines them with newly received financial
observations during incremental training.

The application brings together deep learning, backend APIs, database
management, and frontend development in one system.

### Key highlights

-   🧠 Learn from incoming financial observations.
-   🔄 Update an existing neural network through incremental training.
-   ♻️ Reuse selected historical examples with an Experience Replay
    buffer.
-   🛡️ Help reduce the impact of catastrophic forgetting.
-   📡 Receive data through REST API endpoints.
-   🗄️ Store financial observations in Microsoft SQL Server.
-   💾 Save trained model parameters in a PyTorch checkpoint.
-   🎯 Generate predictions using the saved model.
-   ⚙️ Coordinate training operations through the backend.
-   📊 Use a React dashboard to interact with the application.

### Project at a glance

  Item                      Details
  ------------------------- ---------------------------
  Project                   Continual Learning Engine
  Category                  AI / Machine Learning
  Language                  Python
  Deep learning framework   PyTorch
  Backend                   FastAPI
  Frontend                  React
  Styling                   Tailwind CSS
  Database                  Microsoft SQL Server
  Database integration      SQLAlchemy
  HTTP client               Axios
  Learning approach         Experience Replay
  Model checkpoint          `latest_cl_model.pt`
  Application domain        Financial data streams

------------------------------------------------------------------------

## ⚠️ Problem Statement

### What is catastrophic forgetting?

Catastrophic forgetting happens when a neural network learns new
information but loses some of the knowledge it gained during earlier
training.

For example, imagine a financial prediction model that has learned
patterns from historical financial observations. When new observations
arrive, the model needs to adapt. If it is trained only on those new
observations, its performance on earlier patterns may become worse.

This creates a challenge for systems that need to learn continuously as
new data becomes available.

### Traditional machine learning and continual learning

  -----------------------------------------------------------------------
  Traditional machine learning        Continual learning
  ----------------------------------- -----------------------------------
  Commonly trains on a fixed dataset. Learns across multiple stages as
                                      new data arrives.

  May require a new training run when Can update an existing model
  data changes.                       incrementally.

  Usually focuses on the current      Can combine new data with selected
  training dataset.                   historical data.

  May forget earlier patterns when    Uses methods such as replay to help
  trained only on new data.           reduce forgetting.
  -----------------------------------------------------------------------

### Main challenges

The application focuses on two goals:

1.  **Learn new information:** Update the neural network using newly
    received financial observations.
2.  **Retain earlier knowledge:** Reuse selected historical examples
    during training to help preserve previously learned patterns.

The project addresses these goals using Experience Replay. Replay can
help reduce forgetting, but it does not guarantee that all earlier
knowledge will be retained.

------------------------------------------------------------------------

## 💡 Proposed Solution

The Continual Learning Engine uses an Experience Replay-based workflow.
It combines new observations with selected examples from previous
training stages before updating the existing neural network.

The solution has three main parts.

### 1. Incoming data

New financial observations are received through the backend API.

-   Accept incoming observations through REST endpoints.
-   Store the received records in SQL Server.
-   Make eligible records available to the training workflow.

### 2. Historical replay data

The replay memory buffer keeps selected examples from earlier training
stages.

-   Retain selected historical examples.
-   Retrieve stored examples when another training stage begins.
-   Reuse these examples alongside new observations.

### 3. Incremental model training

The system prepares a combined dataset containing new observations and
replay samples. PyTorch then updates the existing neural network.

The intention is to adapt the model to new data while revisiting earlier
examples, rather than training only on the latest observations.

------------------------------------------------------------------------

## 🚀 Key Features

### 1. Streaming data ingestion

The application accepts incoming financial observations through HTTP API
requests.

-   Receive new financial data points.
-   Store observations in SQL Server.
-   Maintain input features and target labels.
-   Track records used by training operations.

### 2. Experience Replay memory buffer

The replay buffer is the main mechanism used to revisit historical
training examples.

-   Retain selected examples from previous training stages.
-   Retrieve historical samples for later training.
-   Combine replay samples with incoming data.
-   Reuse previous examples during incremental updates.

### 3. Incremental neural network training

The application uses PyTorch to update an existing neural network with
new observations and historical replay samples.

**Training process:**

1.  Retrieve eligible new records.
2.  Select historical examples from replay memory.
3.  Prepare and combine the datasets.
4.  Update the neural network parameters using PyTorch.
5.  Save the updated model checkpoint.

### 4. Background training execution

FastAPI coordinates training operations through backend processing.

-   Start training through backend requests.
-   Run longer training tasks separately from normal API interactions,
    where configured.
-   Coordinate the incremental learning workflow.

### 5. Model checkpointing

The application saves model parameters so they can be reused later.

-   Save the latest trained model.
-   Use `latest_cl_model.pt` as the checkpoint filename.
-   Store checkpoint-related metadata in SQL Server.
-   Load saved parameters for later training or inference.

### 6. Model inference

The inference workflow uses the latest available model checkpoint.

-   Load the saved model parameters.
-   Accept input feature values.
-   Generate predictions.
-   Return prediction results for display in the frontend.

### 7. Interactive dashboard

The React frontend provides an interface for working with the learning
engine.

-   View incoming financial observations.
-   Review Experience Replay information.
-   Access training controls.
-   Test model inference.
-   Review available application metrics.

------------------------------------------------------------------------

## 🔄 How Experience Replay Works

**Experience Replay** is a continual learning technique that stores
selected examples from earlier training stages and reuses them during
later training.

Instead of training only on newly received observations, the system
combines new data with historical samples from the replay memory buffer.

### Stage 1: Initial learning

The neural network is first trained using the available historical
observations. Selected examples are kept for future replay.

``` text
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

### Stage 2: New data arrives

New financial observations are received by FastAPI and stored in SQL
Server.

``` text
      Incoming Data
            |
            v
          FastAPI
            |
            v
    Microsoft SQL Server
            |
            v
   New Training Observations
```

### Stage 3: Retrieve historical samples

The training workflow selects historical examples from the replay
buffer.

``` text
  Experience Replay Buffer
            |
            v
    Retrieve Old Samples
            |
            v
     Historical Examples
```

### Stage 4: Combine the datasets

New observations and historical replay samples are prepared as a
combined training dataset.

``` text
      New Observations
            |
            v
      Combined Dataset
            ^
            |
  Historical Replay Samples
```

### Stage 5: Update the model

The existing neural network is updated using the combined dataset.

``` text
      Combined Dataset
            |
            v
   PyTorch Neural Network
            |
            v
    Updated Model Weights
```

### Stage 6: Save the model and maintain memory

After training, the updated model parameters are saved. The replay
memory is also maintained for future learning stages.

``` text
        Updated Model
            |
       +----+----+
       |         |
       v         v
   Save Model  Maintain Replay
   Checkpoint     Memory
       |         |
       v         v
   Latest Model  Future Replay
```

### Complete learning cycle

``` text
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
   Save Model  Maintain Replay
   Checkpoint     Memory
       |         |
       +----+----+
            |
            v
    Next Learning Cycle
```

**Key idea:** The model learns from new observations while also
revisiting selected historical examples. This helps reduce the risk of
forgetting earlier patterns.

------------------------------------------------------------------------

## 🏗️ System Architecture

The application uses a modular architecture to separate frontend
interaction, backend processing, database operations, and machine
learning tasks.

The React frontend communicates with the FastAPI backend. The backend
coordinates data ingestion, database access, replay sample retrieval,
model training, checkpoint management, and inference.

### High-level architecture

``` text
                  +----------------------+
                  |         User         |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  |    React Frontend    |
                  |    Tailwind CSS      |
                  |      Dashboard       |
                  +----------+-----------+
                             |
                        HTTP Requests
                             |
                             v
                  +----------------------+
                  |       FastAPI        |
                  |      Backend API     |
                  +----------+-----------+
                             |
          +------------------+------------------+
          |                  |                  |
          v                  v                  v
    +-----------+      +-----------+      +-----------+
    |   Data    |      |  Training |      | Inference  |
    | Ingestion |      |  Service  |      |  Service  |
    +-----+-----+      +-----+-----+      +-----+-----+
          |                  |                  |
          v                  v                  |
    +--------------------------------+          |
    |       Microsoft SQL Server     |          |
    |       Streaming Data           |          |
    |       Model Metadata           |          |
    +----------------+---------------+          |
                     |                          |
                     v                          |
            +------------------+                |
            | Experience Replay|                |
            |      Buffer      |                |
            +--------+---------+                |
                     |                          |
                     v                          |
            +------------------+                |
            | PyTorch Neural   |                |
            |     Network      |                |
            +--------+---------+                |
                     |                          |
                     v                          |
            +------------------+                |
            | Model Checkpoint |<---------------+
            | latest_cl_model.pt
            +------------------+
```

### Architecture components

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  React frontend                      Provides the user interface and
                                      dashboard.

  FastAPI                             Receives API requests and
                                      coordinates backend operations.

  Data ingestion                      Accepts incoming financial
                                      observations.

  Training service                    Coordinates incremental model
                                      training.

  Experience Replay buffer            Retains and provides selected
                                      historical examples.

  PyTorch neural network              Performs model training and
                                      inference.

  SQL Server                          Stores incoming observations and
                                      model metadata.

  Model checkpoint                    Stores saved neural network
                                      parameters.
  -----------------------------------------------------------------------

### Architecture benefits

-   Separates application responsibilities into modules.
-   Allows frontend and backend development to be handled independently.
-   Centralizes persistent data storage.
-   Keeps machine learning operations in reusable components.
-   Separates model training from prediction requests.
-   Provides a structure that can be extended as the project grows.

------------------------------------------------------------------------

## 🔁 Continual Learning Workflow

The application follows a repeated learning cycle. New financial
observations are collected, prepared with historical replay samples, and
used to update the existing neural network.

  ------------------------------------------------------------------------
                          Step Operation             Description
  ---------------------------- --------------------- ---------------------
                             1 Data ingestion        Receive new financial
                                                     observations through
                                                     FastAPI.

                             2 Data storage          Store incoming
                                                     records in SQL
                                                     Server.

                             3 Data retrieval        Retrieve eligible
                                                     records for training.

                             4 Replay retrieval      Select historical
                                                     examples from replay
                                                     memory.

                             5 Data preparation      Prepare and combine
                                                     new and historical
                                                     observations.

                             6 Model training        Update the existing
                                                     neural network using
                                                     PyTorch.

                             7 Memory management     Maintain selected
                                                     examples for future
                                                     replay.

                             8 Checkpoint saving     Save the updated
                                                     model parameters.

                             9 Inference             Generate predictions
                                                     using the latest
                                                     available model.

                            10 Dashboard update      Display relevant
                                                     application
                                                     information.
  ------------------------------------------------------------------------

------------------------------------------------------------------------

## 🛠️ Technology Stack

The project combines machine learning, backend development, frontend
development, and database technologies.

### Backend and machine learning

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Backend and machine learning
                                      development.

  PyTorch                             Neural network training and
                                      inference.

  FastAPI                             REST API development.

  SQLAlchemy                          Database interaction from Python.

  Microsoft SQL Server                Persistent storage for financial
                                      observations and model metadata.
  -----------------------------------------------------------------------

### Frontend

  Technology     Purpose
  -------------- --------------------------------------
  React          Interactive dashboard development.
  Tailwind CSS   Responsive interface styling.
  Axios          HTTP communication with the backend.

### Main technical areas

-   Continual Learning
-   Catastrophic Forgetting
-   Experience Replay
-   Incremental Neural Network Training
-   Deep Learning
-   Model Checkpointing
-   Model Inference
-   REST API Development
-   Background Processing
-   Database Management

------------------------------------------------------------------------

## 🗄️ Database Design

Microsoft SQL Server is used as the application's persistent storage
layer. It stores incoming financial observations and model-related
metadata used by the continual learning workflow.

### Main database tables

  -----------------------------------------------------------------------
  Table                               Purpose
  ----------------------------------- -----------------------------------
  `FINANCE.dbo.data_stream`           Stores incoming financial
                                      observations.

  `FINANCE.dbo.model_versions`        Stores model version and
                                      checkpoint-related metadata.
  -----------------------------------------------------------------------

### Data managed by the database

  -----------------------------------------------------------------------
  Data category                       Description
  ----------------------------------- -----------------------------------
  Streaming data                      Incoming financial observations.

  Feature values                      Input values used by the model
                                      during training.

  Target labels                       Corresponding training targets.

  Processing status                   Helps identify records that have or
                                      have not been processed.

  Model metadata                      Information about saved model
                                      checkpoints and versions.
  -----------------------------------------------------------------------

### Database integration

SQLAlchemy is used by the FastAPI backend to communicate with Microsoft
SQL Server.

The database supports:

-   Storing incoming observations.
-   Retrieving training data.
-   Managing record processing information.
-   Maintaining model version metadata.
-   Keeping checkpoint-related information.

------------------------------------------------------------------------

## 💾 Model Checkpointing

Model checkpointing saves trained neural network parameters so the
application can reuse them in later operations.

Instead of initializing a completely new model for every learning cycle,
the application can load a saved checkpoint and continue updating the
model, provided the model architecture and checkpoint format are
compatible.

### Checkpoint workflow

``` text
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
       +----+----+
       |         |
       v         v
    Load Model  Store Metadata
       |
       v
     Inference
```

### Checkpoint details

  Item        Description
  ----------- -----------------------------------------
  File name   `latest_cl_model.pt`
  Framework   PyTorch
  Storage     Local filesystem
  Purpose     Store trained neural network parameters
  Usage       Subsequent training and inference

### Why checkpointing matters

-   Preserves the latest saved model parameters.
-   Avoids unnecessary reinitialization and initial training.
-   Supports continued model updates.
-   Allows the saved model to be reused for inference.
-   Supports model tracking when checkpoint metadata is maintained.

------------------------------------------------------------------------

## 🖥️ Application Screenshots

Add screenshots of your actual application in the `screenshots/`
directory. The paths below are examples; make sure the filenames match
the images committed to your repository.

### 1. Main dashboard

![Main Dashboard](screenshots/dashboard.png)

### 2. Experience Replay

![Experience Replay](screenshots/experience-replay.png)

### 3. Model training

![Model Training](screenshots/model-training.png)

### 4. Model inference

![Model Inference](screenshots/model-inference.png)

------------------------------------------------------------------------

## 🚀 Installation and Setup

Follow these steps to set up the project on your local machine.

### Prerequisites

Install the following tools before starting:

-   Python 3.9 or later
-   Node.js and npm
-   Microsoft SQL Server
-   SQL Server Management Studio (SSMS)
-   Git
-   Visual Studio Code or another code editor

### 1. Clone the repository

Replace `YOUR_REPOSITORY_URL` with your actual Git repository URL.

``` bash
git clone YOUR_REPOSITORY_URL
cd Continual-Learning-Engine
```

### 2. Set up the backend

Open a terminal and move into the backend directory:

``` bash
cd backend
```

Create a virtual environment:

``` bash
python -m venv venv
```

Activate the virtual environment.

**Windows:**

``` powershell
venv\Scripts\activate
```

**Linux / macOS:**

``` bash
source venv/bin/activate
```

Install the backend dependencies:

``` bash
pip install -r requirements.txt
```

### 3. Configure the database

1.  Open SQL Server Management Studio.
2.  Connect to your SQL Server instance.
3.  Create or select the application database.
4.  Configure the database connection string used by the backend.
5.  Ensure the required tables are available.

**Configuration reminder:** Keep database credentials outside source
control. Use environment variables or a local `.env` file, and do not
commit passwords or other secrets to Git.

### 4. Set up the frontend

Open a separate terminal and move to the frontend directory from the
repository root:

``` bash
cd frontend
```

Install the frontend dependencies:

``` bash
npm install
```

------------------------------------------------------------------------

## ▶️ Running the Application

Run the backend and frontend in separate terminals.

### 1. Start the backend

In the backend terminal, activate the virtual environment and run:

``` bash
uvicorn main:app --reload
```

This command assumes the FastAPI application is available as `app`
inside `backend/main.py`. If your entry point or application variable
has a different name, update the command accordingly.

**Backend:**

``` text
http://127.0.0.1:8000
```

**FastAPI interactive API documentation:**

``` text
http://127.0.0.1:8000/docs
```

### 2. Start the frontend

In another terminal, move to the frontend directory and run:

``` bash
npm run dev
```

The React development server will print its local URL in the terminal.
Open that URL in your browser to access the dashboard.

------------------------------------------------------------------------

## 📂 Project Structure

The following is an **illustrative structure** showing one way to
organize the main parts of the application. Update it to match the
actual files and folders in your repository.

``` text
Continual-Learning-Engine/
│
├── backend/
│   ├── main.py
│   ├── api/
│   │   └── ...
│   ├── models/
│   │   └── ...
│   ├── services/
│   │   ├── data_ingestion.py
│   │   ├── training_service.py
│   │   ├── replay_memory.py
│   │   └── inference_service.py
│   ├── database/
│   │   └── ...
│   ├── checkpoints/
│   │   └── latest_cl_model.pt
│   ├── requirements.txt
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── ...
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

------------------------------------------------------------------------

## 🧪 Core Technical Concepts

  -----------------------------------------------------------------------
  Concept                             Explanation
  ----------------------------------- -----------------------------------
  Continual Learning                  Allows a model to learn from new
                                      information across multiple
                                      training stages.

  Catastrophic Forgetting             The loss of previously learned
                                      patterns when a model learns new
                                      information.

  Experience Replay                   Stores selected historical examples
                                      and reuses them during later
                                      training.

  Incremental Training                Updates an existing model using
                                      newly available observations.

  Neural Network                      A computational model that learns
                                      patterns through connected layers
                                      and parameters.

  Model Checkpointing                 Saves model parameters so they can
                                      be loaded and reused.

  Model Inference                     Uses a trained model to generate
                                      predictions.

  REST API                            Allows frontend and backend
                                      components to communicate through
                                      HTTP requests.

  Background Processing               Runs longer tasks separately from
                                      regular application interactions.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🎯 Project Objectives

-   Develop a machine learning application that supports continual
    learning.
-   Understand the challenge of catastrophic forgetting.
-   Implement Experience Replay using PyTorch.
-   Process incoming financial observations.
-   Update an existing neural network through incremental training.
-   Integrate machine learning functionality with FastAPI.
-   Manage financial data using Microsoft SQL Server.
-   Build an interactive dashboard using React.
-   Understand model checkpointing and inference.

------------------------------------------------------------------------

## 📚 Learning Outcomes

This project provides practical experience in machine learning and
full-stack software development.

### Machine learning and deep learning

-   Understanding continual learning and catastrophic forgetting.
-   Implementing Experience Replay for neural networks.
-   Developing incremental training workflows using PyTorch.
-   Understanding model training and inference.
-   Saving and reusing model checkpoints.

### Backend development

-   Developing REST APIs with FastAPI.
-   Managing incoming data through backend services.
-   Connecting machine learning models to backend applications.
-   Organizing training and inference workflows.
-   Working with background processing.

### Database management

-   Working with Microsoft SQL Server.
-   Connecting Python applications to databases using SQLAlchemy.
-   Managing incoming financial observations.
-   Maintaining model-related metadata.

### Frontend development

-   Building interactive dashboards using React.
-   Styling interfaces with Tailwind CSS.
-   Communicating with backend APIs using Axios.
-   Displaying training and inference information.

### Software engineering

-   Designing a modular application architecture.
-   Integrating frontend and backend components.
-   Organizing machine learning workflows.
-   Understanding common challenges in ML application development.

------------------------------------------------------------------------

## 🔮 Future Enhancements

The project can be extended with additional features to improve model
evaluation, memory management, and application monitoring.

### Machine learning improvements

-   [ ] **Elastic Weight Consolidation (EWC):** Add another continual
    learning technique for comparison.
-   [ ] **Advanced replay sampling:** Experiment with different methods
    for selecting historical samples.
-   [ ] **Configurable memory capacity:** Allow the replay buffer size
    to be configured.
-   [ ] **Forgetting evaluation:** Add metrics to measure how much
    performance changes on earlier data.
-   [ ] **Model performance comparison:** Compare model performance
    before and after incremental training.
-   [ ] **Multiple data streams:** Support additional data sources or
    prediction tasks.

### Model management

-   [ ] **Model version history:** Track and restore earlier model
    checkpoints.
-   [ ] **Training history:** Store details of previous training runs.
-   [ ] **Configurable training:** Allow users to configure batch size
    and other training parameters.
-   [ ] **Training job management:** Improve visibility into background
    training status.
-   [ ] **Model evaluation:** Evaluate predictions using a separate
    historical test dataset.

### Dashboard improvements

-   [ ] **Training visualization:** Display training progress and
    metrics.
-   [ ] **Performance analytics:** Provide detailed model performance
    reports.
-   [ ] **Replay memory monitoring:** Show the number of stored
    historical samples.
-   [ ] **Model comparison dashboard:** Compare different model
    versions.
-   [ ] **Real-time monitoring:** Display training and inference updates
    in real time.

------------------------------------------------------------------------

## 👨‍💻 Project Information

The **Continual Learning Engine** explores how neural networks can adapt
to incoming data while reducing the risk of catastrophic forgetting.

By combining PyTorch, Experience Replay, FastAPI, React, and Microsoft
SQL Server, the project demonstrates how a continual learning workflow
can be integrated into a full-stack software application.

  Detail                    Description
  ------------------------- ---------------------------
  Project name              Continual Learning Engine
  Category                  AI / Machine Learning
  Programming language      Python
  Deep learning framework   PyTorch
  Backend                   FastAPI
  Frontend                  React
  Styling                   Tailwind CSS
  Database                  Microsoft SQL Server
  Database interaction      SQLAlchemy
  HTTP client               Axios
  Learning technique        Experience Replay
  Model checkpoint          `latest_cl_model.pt`
  Application domain        Financial data streams

------------------------------------------------------------------------

```{=html}
<p align="center">
```
`<strong>`{=html}🧠 Learn Continuously. Adapt
Incrementally.`</strong>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
Building Neural Networks That Learn from New Data While Revisiting the
Past.
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<strong>`{=html}Built with Python, PyTorch, FastAPI, React, and
Microsoft SQL Server.`</strong>`{=html}
```{=html}
</p>
```
