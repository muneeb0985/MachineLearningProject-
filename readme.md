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
-   [Proposed Approach](#-proposed-approach)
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
-   [Core Concepts](#-core-concepts)
-   [Project Objectives and Learning
    Outcomes](#-project-objectives-and-learning-outcomes)
-   [Future Enhancements](#-future-enhancements)
-   [Project Information](#-project-information)

------------------------------------------------------------------------

## 📖 Overview

The **Continual Learning Engine** is a full-stack machine learning
application that explores how a neural network can learn from incoming
financial observations over multiple training stages without being
initialized from scratch for every update.

A common challenge in continual learning is **catastrophic forgetting**.
This happens when a model learns new information but loses some patterns
acquired during earlier training.

To help address this problem, the project uses **Experience Replay**.
Selected examples from earlier training stages are retained in a memory
buffer and reused alongside new observations when the model is updated.

The application brings together a PyTorch learning workflow, a FastAPI
backend, a React dashboard, and Microsoft SQL Server for data and
model-related metadata.

### Project at a glance

  Item                      Details
  ------------------------- ---------------------------
  Project                   Continual Learning Engine
  Category                  AI / Machine Learning
  Application domain        Financial data streams
  Language                  Python
  Deep learning framework   PyTorch
  Backend                   FastAPI
  Frontend                  React
  Styling                   Tailwind CSS
  Database                  Microsoft SQL Server
  Database integration      SQLAlchemy
  Frontend HTTP client      Axios
  Learning technique        Experience Replay
  Model checkpoint          `latest_cl_model.pt`

------------------------------------------------------------------------

## ⚠️ Problem Statement

Traditional machine learning workflows often train a model using a fixed
dataset. When new observations become available, a model may need to be
updated.

If the model is trained only on the new observations, it can become less
effective on patterns learned previously. This issue is known as
**catastrophic forgetting**.

For example, a financial prediction model may learn relationships from
an initial set of financial observations. When new observations arrive,
the model should adapt to them while retaining useful knowledge from
earlier data.

The project focuses on two related goals:

1.  **Learn from new observations:** update the existing neural network
    as additional data becomes available.
2.  **Revisit previous observations:** use selected historical examples
    during later training stages to help reduce forgetting.

Experience Replay is used to support these goals. It can reduce the
impact of forgetting, but it does not guarantee that all previously
learned knowledge will be retained.

------------------------------------------------------------------------

## 💡 Proposed Approach

The application uses an Experience Replay-based incremental training
workflow.

Rather than updating the neural network using only newly received
observations, the training process combines new observations with
selected historical examples from the replay memory.

The approach has three main parts:

### 1. Incoming observations

-   Receive financial observations through backend API requests.
-   Store incoming records in Microsoft SQL Server.
-   Retrieve eligible records for model training.

### 2. Historical replay memory

-   Retain selected examples from previous training stages.
-   Retrieve stored examples when another training stage begins.
-   Combine replay examples with newly received observations.

### 3. Incremental model update

-   Prepare a combined training dataset.
-   Update the existing neural network using PyTorch.
-   Save the updated model parameters in a checkpoint for later use.

------------------------------------------------------------------------

## 🚀 Key Features

### 1. Financial data ingestion

The backend accepts incoming financial observations through HTTP API
requests.

-   Receive new data points.
-   Store observations in SQL Server.
-   Maintain input features and target labels.
-   Track records involved in the training workflow.

### 2. Experience Replay memory

The replay buffer retains selected historical examples for use in later
training stages.

-   Store selected examples from earlier training.
-   Retrieve historical samples for subsequent updates.
-   Combine replay samples with new observations.
-   Revisit previous examples during incremental training.

### 3. Incremental neural network training

PyTorch is used to update an existing neural network using a combined
dataset.

**Training sequence:**

1.  Retrieve eligible new records.
2.  Select historical examples from replay memory.
3.  Prepare and combine the datasets.
4.  Update the neural network parameters.
5.  Save the updated model checkpoint.

### 4. Backend-coordinated training

FastAPI provides the API layer used to coordinate application
operations.

-   Receive frontend requests.
-   Coordinate data ingestion and training operations.
-   Keep model-related operations within backend services.
-   Support separate execution of longer training tasks where
    configured.

### 5. Model checkpointing

The application saves trained model parameters so they can be loaded
again.

-   Save the latest trained model.
-   Use `latest_cl_model.pt` as the checkpoint filename.
-   Maintain checkpoint-related metadata in SQL Server.
-   Load saved parameters for later training or inference.

### 6. Model inference

The inference workflow uses the latest available model checkpoint.

-   Load saved model parameters.
-   Accept input feature values.
-   Generate predictions.
-   Return prediction results for the frontend.

### 7. React dashboard

The frontend provides an interface for interacting with the learning
engine.

-   View incoming financial observations.
-   Review Experience Replay information.
-   Access training controls.
-   Test model inference.
-   Review available application metrics.

------------------------------------------------------------------------

## 🔄 How Experience Replay Works

Experience Replay stores selected examples from earlier training stages
and reuses them during later training. This gives the model an
opportunity to revisit previous examples while learning from new data.

### Step 1 --- Initial learning

The neural network is initially trained using the available historical
observations. Selected examples are retained in the replay buffer.

``` text
Historical Data
      |
      v
Initial Model Training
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

### Step 2 --- New observations arrive

New financial observations are submitted to the backend and stored in
SQL Server.

``` text
Incoming Financial Data
          |
          v
        FastAPI
          |
          v
   Microsoft SQL Server
          |
          v
   New Training Records
```

### Step 3 --- Retrieve replay samples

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

### Step 4 --- Combine the data

New observations and historical replay samples are prepared as one
training dataset.

``` text
 New Observations       Historical Replay Samples
        |                         |
        +------------+------------+
                     |
                     v
              Combined Dataset
```

### Step 5 --- Update the model

The existing neural network is updated using the combined dataset.

``` text
Combined Dataset
       |
       v
PyTorch Neural Network
       |
       v
Updated Model Parameters
```

### Step 6 --- Save and prepare for the next cycle

The updated model parameters are saved. The replay memory is maintained
for future training stages.

``` text
              Updated Model
                    |
             +------+------+
             |             |
             v             v
       Save Checkpoint  Maintain Replay
                            Memory
             |             |
             +------+------+
                    |
                    v
             Next Learning Cycle
```

**Key idea:** the model is trained on new observations while also
revisiting selected historical examples. This helps reduce the risk of
catastrophic forgetting.

------------------------------------------------------------------------

## 🏗️ System Architecture

The application separates the user interface, API layer, data storage,
and machine learning operations into distinct components.

The React frontend communicates with FastAPI through HTTP requests.
FastAPI coordinates data ingestion, database access, training,
checkpoint management, and inference.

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
       +-------------+    +-------------+    +-------------+
       |    Data     |    |   Training  |    |  Inference  |
       |  Ingestion  |    |   Service   |    |   Service   |
       +------+------+    +------+------+    +------+------+
              |                  |                  |
              |                  v                  |
              |          +---------------+          |
              |          | Experience    |          |
              |          | Replay Buffer |          |
              |          +-------+-------+          |
              |                  |                  |
              v                  v                  |
       +------------------------------------------------+
       |              Microsoft SQL Server              |
       |        Financial Data and Model Metadata       |
       +------------------------------------------------+
                                 |
                                 v
                       +------------------+
                       | PyTorch Neural   |
                       |     Network      |
                       +--------+---------+
                                |
                                v
                       +------------------+
                       | Model Checkpoint |
                       | latest_cl_model.pt
                       +------------------+
```

### Architecture components

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  React frontend                      Provides the dashboard and user
                                      interaction.

  FastAPI                             Receives API requests and
                                      coordinates backend operations.

  Data ingestion                      Accepts incoming financial
                                      observations.

  Training service                    Coordinates incremental model
                                      training.

  Experience Replay buffer            Retains and supplies selected
                                      historical examples.

  PyTorch neural network              Performs model training and
                                      inference.

  SQL Server                          Stores incoming observations and
                                      model metadata.

  Model checkpoint                    Stores saved neural network
                                      parameters.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🔁 Continual Learning Workflow

The application follows a repeated learning cycle:

  -----------------------------------------------------------------------
  Step                    Operation               Description
  ----------------------- ----------------------- -----------------------
  1                       Data ingestion          Receive new financial
                                                  observations through
                                                  FastAPI.

  2                       Data storage            Store incoming records
                                                  in SQL Server.

  3                       Data retrieval          Retrieve eligible
                                                  records for training.

  4                       Replay retrieval        Select historical
                                                  examples from replay
                                                  memory.

  5                       Data preparation        Combine new
                                                  observations and replay
                                                  samples.

  6                       Model training          Update the existing
                                                  neural network using
                                                  PyTorch.

  7                       Memory management       Maintain selected
                                                  examples for future
                                                  replay.

  8                       Checkpoint saving       Save the updated model
                                                  parameters.

  9                       Inference               Generate predictions
                                                  using the latest
                                                  available model.

  10                      Dashboard update        Display relevant
                                                  application
                                                  information.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🛠️ Technology Stack

### Backend and machine learning

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Backend and machine learning
                                      development.

  PyTorch                             Neural network training and
                                      inference.

  FastAPI                             REST API development.

  SQLAlchemy                          Python database integration.

  Microsoft SQL Server                Persistent storage for financial
                                      observations and model metadata.
  -----------------------------------------------------------------------

### Frontend

  Technology     Purpose
  -------------- --------------------------------------
  React          Interactive dashboard development.
  Tailwind CSS   Interface styling.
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

Microsoft SQL Server is used as the persistent storage layer for
incoming financial observations and model-related metadata.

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

SQLAlchemy is used by the FastAPI backend to communicate with SQL
Server. The database supports data storage, training-data retrieval,
processing information, and checkpoint metadata management.

------------------------------------------------------------------------

## 💾 Model Checkpointing

Model checkpointing saves trained neural network parameters so they can
be reused in later operations.

Instead of initializing a completely new model for every learning cycle,
the application can load a saved checkpoint and continue updating the
model, provided that the model architecture and checkpoint format are
compatible.

### Checkpoint workflow

``` text
Incremental Training
        |
        v
 Updated Parameters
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
Inference or Further Training
```

### Checkpoint details

  Item        Description
  ----------- ------------------------------------------
  File name   `latest_cl_model.pt`
  Framework   PyTorch
  Storage     Local filesystem
  Purpose     Store trained neural network parameters.
  Usage       Subsequent training and inference.

### Why checkpointing matters

-   Preserves the latest saved model parameters.
-   Avoids unnecessary model reinitialization.
-   Supports continued model updates.
-   Allows the saved model to be reused for inference.
-   Supports model tracking when checkpoint metadata is maintained.

------------------------------------------------------------------------

## 🖥️ Application Screenshots

Add actual application screenshots to the `screenshots/` directory. The
paths below are placeholders and should match the filenames in your
repository.

### Main dashboard

![Main Dashboard](screenshots/dashboard.png)

### Experience Replay

![Experience Replay](screenshots/experience-replay.png)

### Model training

![Model Training](screenshots/model-training.png)

### Model inference

![Model Inference](screenshots/model-inference.png)

------------------------------------------------------------------------

## 🚀 Installation and Setup

Follow these steps to configure the project locally.

### Prerequisites

Install the following tools:

-   Python 3.9 or later
-   Node.js and npm
-   Microsoft SQL Server
-   SQL Server Management Studio (SSMS)
-   Git
-   Visual Studio Code or another code editor

### 1. Clone the repository

Replace `YOUR_REPOSITORY_URL` with the actual repository URL.

``` bash
git clone YOUR_REPOSITORY_URL
cd Continual-Learning-Engine
```

### 2. Set up the backend

Navigate to the backend directory:

``` bash
cd backend
```

Create a virtual environment:

``` bash
python -m venv venv
```

Activate it.

**Windows PowerShell:**

``` powershell
venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

``` bat
venv\Scripts\activate
```

**Linux / macOS:**

``` bash
source venv/bin/activate
```

Install the dependencies:

``` bash
pip install -r requirements.txt
```

### 3. Configure the database

1.  Open SQL Server Management Studio.
2.  Connect to your SQL Server instance.
3.  Create or select the application database.
4.  Configure the database connection string used by the backend.
5.  Ensure the required tables are available.

**Security note:** Keep database credentials outside source control. Use
environment variables or a local `.env` file, and do not commit
passwords or other secrets to Git.

### 4. Set up the frontend

Open another terminal from the repository root and navigate to the
frontend directory:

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

From the `backend` directory, activate the virtual environment and run:

``` bash
uvicorn main:app --reload
```

This command assumes the FastAPI instance is named `app` and is defined
in `backend/main.py`. If your entry point or application variable has a
different name, adjust the command.

**Backend:**

``` text
http://127.0.0.1:8000
```

**FastAPI interactive documentation:**

``` text
http://127.0.0.1:8000/docs
```

### 2. Start the frontend

From the `frontend` directory, run:

``` bash
npm run dev
```

Open the local URL printed in the terminal to access the dashboard.

------------------------------------------------------------------------

## 📂 Project Structure

The structure below is illustrative. Update it to reflect the actual
folders and files in your repository.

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

## 🧪 Core Concepts

  -----------------------------------------------------------------------
  Concept                             Explanation
  ----------------------------------- -----------------------------------
  Continual Learning                  Enables a model to learn from new
                                      information across multiple
                                      training stages.

  Catastrophic Forgetting             Loss of previously learned patterns
                                      while learning new information.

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

  REST API                            Enables frontend and backend
                                      communication through HTTP
                                      requests.

  Background Processing               Runs longer tasks separately from
                                      regular application interactions.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🎯 Project Objectives and Learning Outcomes

This project provides practical experience in developing and integrating
a machine learning workflow into a full-stack application.

### Project objectives

-   Develop an application that supports continual learning.
-   Understand the challenge of catastrophic forgetting.
-   Implement Experience Replay using PyTorch.
-   Process incoming financial observations.
-   Update an existing neural network through incremental training.
-   Integrate machine learning functionality with FastAPI.
-   Manage financial data using Microsoft SQL Server.
-   Build an interactive dashboard using React.
-   Work with model checkpointing and inference.

### Machine learning and deep learning

-   Understand continual learning and catastrophic forgetting.
-   Implement Experience Replay for neural networks.
-   Develop incremental training workflows using PyTorch.
-   Work with model training and inference.
-   Save and reuse model checkpoints.

### Backend and database development

-   Develop REST APIs using FastAPI.
-   Manage incoming data through backend services.
-   Connect machine learning models to backend applications.
-   Work with Microsoft SQL Server and SQLAlchemy.
-   Maintain model-related metadata.

### Frontend and software engineering

-   Build interactive dashboards using React.
-   Style interfaces with Tailwind CSS.
-   Communicate with backend APIs using Axios.
-   Design a modular application architecture.
-   Integrate frontend, backend, database, and machine learning
    components.

------------------------------------------------------------------------

## 🔮 Future Enhancements

The following items are possible improvements and are not presented as
currently implemented features.

### Machine learning improvements

-   [ ] **Elastic Weight Consolidation (EWC):** Add another continual
    learning technique for comparison.
-   [ ] **Advanced replay sampling:** Experiment with different
    historical sample selection strategies.
-   [ ] **Configurable memory capacity:** Allow the replay buffer size
    to be configured.
-   [ ] **Forgetting evaluation:** Measure performance changes on
    previously learned data.
-   [ ] **Model performance comparison:** Compare performance before and
    after incremental training.
-   [ ] **Multiple data streams:** Support additional data sources and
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
-   [ ] **Live monitoring:** Display training and inference updates as
    they become available.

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
  Database integration      SQLAlchemy
  HTTP client               Axios
  Learning technique        Experience Replay
  Model checkpoint          `latest_cl_model.pt`
  Application domain        Financial data streams

------------------------------------------------------------------------

```{=html}
<p align="center">
```
`<strong>`{=html}🧠 Learn Continuously. Adapt
Incrementally.`</strong>`{=html}`<br>`{=html} Building neural networks
that learn from new data while revisiting the
past.`<br>`{=html}`<br>`{=html} `<strong>`{=html}Built with Python,
PyTorch, FastAPI, React, and Microsoft SQL Server.`</strong>`{=html}
```{=html}
</p>
```
