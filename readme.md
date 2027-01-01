# 🧠 Continual Learning Engine

### Incremental Neural Network Training · Experience Replay · Deep Learning

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python">   \<img src="[https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge\&logo=pytorch\&logoColor=white)" alt="PyTorch">   \<img src="[https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge\&logo=fastapi\&logoColor=white)" alt="FastAPI">   \<img src="[https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge\&logo=react\&logoColor=black)" alt="React">   \<img src="[https://img.shields.io/badge/SQL_Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white](https://img.shields.io/badge/SQL_Server-Database-CC2927?style=for-the-badge\&logo=microsoftsqlserver\&logoColor=white)" alt="SQL Server">   \<img src="[https://img.shields.io/badge/Tailwind_CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white](https://img.shields.io/badge/Tailwind_CSS-Styling-06B6D4?style=for-the-badge\&logo=tailwindcss\&logoColor=white)" alt="Tailwind CSS"> \</p>

\<p align="center">   \<strong>Continual Learning · Experience Replay · Incremental Training · Model Checkpointing\</strong> \</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Proposed Solution](#-proposed-solution)
- [Key Features](#-key-features)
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
- [Core Concepts](#-core-concepts)
- [Project Objectives and Learning Outcomes](#-project-objectives-and-learning-outcomes)
- [Future Enhancements](#-future-enhancements)
- [Project Information](#-project-information)

---

## 📖 Overview

**Continual Learning Engine** is a full-stack machine learning application that explores how neural networks can continuously learn from incoming financial data while retaining previously acquired knowledge.

Traditional machine learning models are usually trained on fixed datasets. When new data becomes available, retraining a model using only recent observations can cause it to forget patterns learned during previous training stages.

This problem is known as **Catastrophic Forgetting**.

To address this challenge, the project implements **Experience Replay**, a continual learning technique that stores selected historical training examples and reintroduces them during subsequent training sessions.

Instead of learning exclusively from new observations, the neural network learns from a combination of new data and previously stored examples.

### Project at a Glance

| Category                | Details                                    |
| ----------------------- | ------------------------------------------ |
| Project Name            | Continual Learning Engine                  |
| Domain                  | Artificial Intelligence / Machine Learning |
| Application Domain      | Financial Data Streams                     |
| Programming Language    | Python                                     |
| Deep Learning Framework | PyTorch                                    |
| Learning Technique      | Experience Replay                          |
| Backend                 | FastAPI                                    |
| Frontend                | React                                      |
| Styling                 | Tailwind CSS                               |
| Database                | Microsoft SQL Server                       |
| ORM                     | SQLAlchemy                                 |
| HTTP Client             | Axios                                      |
| Model Checkpoint        | `latest_cl_model.pt`                       |

### Project Highlights

- Continuous learning from incoming financial observations.
- Experience Replay for revisiting historical training examples.
- Incremental neural network training using PyTorch.
- Persistent financial data storage using SQL Server.
- Backend integration through FastAPI.
- Interactive frontend dashboard using React.
- Model checkpointing for saving and reusing trained parameters.

---

## ⚠️ Problem Statement

Traditional machine learning systems generally operate using static datasets and predefined training stages.

When new observations arrive, a model needs to learn from the additional information. However, training exclusively on new data can negatively affect its performance on previously learned patterns.

This phenomenon is called **Catastrophic Forgetting**.

For example, consider a financial prediction model initially trained on historical financial observations.

When new financial records become available, the model should adapt to the latest information without completely losing its understanding of earlier patterns.

The project focuses on two major challenges:

1. **Learning New Information:** Enable an existing neural network to learn from newly received financial observations.
2. **Retaining Previous Knowledge:** Reintroduce selected historical training examples to reduce the risk of catastrophic forgetting.

The system addresses these challenges through Experience Replay, combining new observations with previously stored examples during incremental training.

---

## 💡 Proposed Solution

The proposed solution is an Experience Replay-based continual learning system.

Instead of training the neural network exclusively on newly received observations, the application combines recent data with selected historical examples stored in a replay memory.

The solution consists of three main components.

### 1. Financial Data Ingestion

- Receive new financial observations through API requests.
- Store incoming records in Microsoft SQL Server.
- Retrieve eligible observations for model training.
- Maintain input features and corresponding target labels.

### 2. Experience Replay Memory

- Retain selected examples from previous training stages.
- Retrieve historical samples during subsequent training.
- Combine historical and newly received observations.
- Reintroduce previous information into the learning process.

### 3. Incremental Model Training

- Prepare a combined training dataset.
- Load the existing neural network.
- Update model parameters using PyTorch.
- Save the updated model checkpoint.
- Reuse the saved model for future training and inference.

---

## 🚀 Key Features

### 1. Financial Data Ingestion

The backend accepts financial observations through HTTP API requests.

**Capabilities:**

- Receive incoming financial data.
- Store observations in SQL Server.
- Maintain input features and target labels.
- Retrieve eligible records for training.
- Support the continuous arrival of new observations.

### 2. Experience Replay Memory

Experience Replay maintains selected historical examples for subsequent training sessions.

**Capabilities:**

- Store selected historical training samples.
- Retrieve previously stored examples.
- Combine historical and newly received observations.
- Revisit earlier examples during incremental learning.
- Reduce the risk of catastrophic forgetting.

### 3. Incremental Neural Network Training

The system uses PyTorch to update an existing neural network using a combined training dataset.

**Training Process:**

1. Retrieve newly available training records.
2. Select historical examples from replay memory.
3. Combine both datasets.
4. Prepare the training data.
5. Update the existing neural network.
6. Save the updated model parameters.

### 4. Backend-Coordinated Training

FastAPI provides the backend API layer responsible for coordinating application operations.

**Responsibilities:**

- Handle frontend API requests.
- Coordinate financial data ingestion.
- Manage database communication.
- Trigger model training operations.
- Support separate execution of longer training tasks where configured.
- Return training and inference results to the frontend.

### 5. Model Checkpointing

The application saves trained model parameters for future use.

**Capabilities:**

- Save the latest trained model.
- Maintain the checkpoint `latest_cl_model.pt`.
- Store checkpoint-related metadata in SQL Server.
- Reload saved parameters for subsequent training.
- Reuse trained parameters for inference.

### 6. Model Inference

The application uses the latest available model checkpoint to generate predictions.

**Process:**

1. Load saved model parameters.
2. Accept input feature values.
3. Process inputs through the trained neural network.
4. Generate prediction results.
5. Return results to the frontend.

### 7. React Dashboard

The frontend provides an interface for interacting with the continual learning system.

**Dashboard Capabilities:**

- View incoming financial observations.
- Review Experience Replay information.
- Access model training controls.
- Test model inference.
- Review available application metrics.
- Interact with backend services through API requests.

---

## 🔄 How Experience Replay Works

Experience Replay allows a neural network to revisit selected historical examples while learning from new observations.

This helps reduce the risk of catastrophic forgetting by maintaining access to previously learned information.

### Step 1: Initial Learning

The neural network is initially trained using available historical financial observations.

Selected examples are retained in the replay memory.

```text
       Historical Financial Data
                  |
                  v
           Initial Training
                  |
                  v
            Neural Network
                  |
                  v
       Select Historical Samples
                  |
                  v
       Experience Replay Buffer
```

### Step 2: New Observations Arrive

New financial observations are received through FastAPI and stored in SQL Server.

```text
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

### Step 3: Retrieve Historical Samples

The training process retrieves selected historical examples from the replay buffer.

```text
       Experience Replay Buffer
                  |
                  v
         Retrieve Old Samples
                  |
                  v
          Historical Examples
```

### Step 4: Combine Training Data

New observations and historical replay samples are combined into a single training dataset.

```text
      New Observations       Historical Samples
             |                       |
             |                       |
             +-----------+-----------+
                         |
                         v
                 Combined Dataset
```

### Step 5: Update the Neural Network

The combined dataset is used to update the existing neural network.

```text
               Combined Dataset
                      |
                      v
             PyTorch Neural Network
                      |
                      v
             Updated Model Parameters
```

### Step 6: Save the Updated Model

The updated model parameters are saved, and replay memory is maintained for subsequent learning cycles.

```text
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

**Key Idea:** The model learns from new financial observations while revisiting selected historical examples, helping it retain previously acquired knowledge.

---

## 🏗️ System Architecture

The application follows a modular architecture that separates frontend interaction, backend services, database operations, and machine learning functionality.

The React frontend communicates with FastAPI through HTTP requests.

FastAPI coordinates data ingestion, training, database operations, model checkpointing, and inference.

### High-Level Architecture

```text
                    +----------------------+
                    |         User         |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    |    React Frontend    |
                    |     Tailwind CSS     |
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
             +-----------------+-----------------+
             |                 |                 |
             v                 v                 v
      +-------------+   +-------------+   +-------------+
      |    Data     |   |   Training  |   |  Inference  |
      |  Ingestion  |   |   Service   |   |   Service   |
      +------+------+   +------+------+   +------+------+
             |                 |                 |
             |                 v                 |
             |          +-------------+          |
             |          | Experience  |          |
             |          | Replay      |          |
             |          | Buffer      |          |
             |          +------+------+          |
             |                 |                 |
             +-----------------+-----------------+
                               |
                               v
                    +----------------------+
                    |   Microsoft SQL      |
                    |      Server          |
                    |                      |
                    |   Financial Data     |
                    |   Model Metadata     |
                    +----------------------+
                               |
                               v
                    +----------------------+
                    |   PyTorch Neural     |
                    |       Network        |
                    +----------+-----------+
                               |
                               v
                    +----------------------+
                    |   Model Checkpoint   |
                    |  latest_cl_model.pt  |
                    +----------------------+
```

### Architecture Components

| Component                | Responsibility                                           |
| ------------------------ | -------------------------------------------------------- |
| React Frontend           | Provides the application dashboard and user interaction. |
| FastAPI                  | Handles API requests and coordinates backend operations. |
| Data Ingestion           | Receives incoming financial observations.                |
| Training Service         | Coordinates incremental model training.                  |
| Experience Replay Buffer | Retains selected historical training examples.           |
| PyTorch Neural Network   | Performs model training and inference.                   |
| SQL Server               | Stores financial observations and model metadata.        |
| Model Checkpoint         | Stores saved neural network parameters.                  |

---

## 🔁 Continual Learning Workflow

The application follows a repeated learning cycle.

| Step | Operation         | Description                                            |
| ---- | ----------------- | ------------------------------------------------------ |
| 1    | Data Ingestion    | Receive new financial observations through FastAPI.    |
| 2    | Data Storage      | Store incoming observations in SQL Server.             |
| 3    | Data Retrieval    | Retrieve eligible records for training.                |
| 4    | Replay Retrieval  | Select historical samples from replay memory.          |
| 5    | Data Preparation  | Combine new observations and historical samples.       |
| 6    | Model Training    | Update the existing neural network using PyTorch.      |
| 7    | Memory Management | Maintain selected historical examples.                 |
| 8    | Checkpoint Saving | Save updated model parameters.                         |
| 9    | Model Inference   | Generate predictions using the latest available model. |
| 10   | Dashboard Update  | Display relevant application information.              |

### Learning Cycle Overview

```text
       New Financial Observations
                   |
                   v
             Data Storage
                   |
                   v
          Retrieve Training Data
                   |
                   v
          Retrieve Replay Samples
                   |
                   v
           Combine Training Data
                   |
                   v
           Incremental Training
                   |
                   v
            Update Model
                   |
                   v
           Save Checkpoint
                   |
                   v
           Model Inference
                   |
                   v
          Next Learning Cycle
```

---

## 🛠️ Technology Stack

### Backend and Machine Learning

| Technology           | Purpose                                                           |
| -------------------- | ----------------------------------------------------------------- |
| Python               | Backend and machine learning development.                         |
| PyTorch              | Neural network training and inference.                            |
| FastAPI              | REST API development.                                             |
| SQLAlchemy           | Database integration.                                             |
| Microsoft SQL Server | Persistent storage for financial observations and model metadata. |

### Frontend

| Technology   | Purpose                                          |
| ------------ | ------------------------------------------------ |
| React        | Interactive dashboard development.               |
| Tailwind CSS | Frontend styling.                                |
| Axios        | HTTP communication between frontend and backend. |

### Main Technical Areas

- Continual Learning
- Catastrophic Forgetting
- Experience Replay
- Incremental Neural Network Training
- Deep Learning
- Model Checkpointing
- Model Inference
- REST API Development
- Database Management
- Full-Stack Application Development

---

## 🗄️ Database Design

Microsoft SQL Server is used as the persistent storage layer for incoming financial observations and model-related metadata.

### Main Database Tables

| Table                        | Purpose                                               |
| ---------------------------- | ----------------------------------------------------- |
| `FINANCE.dbo.data_stream`    | Stores incoming financial observations.               |
| `FINANCE.dbo.model_versions` | Stores model version and checkpoint-related metadata. |

### Data Managed by the Database

| Data Category     | Description                                                       |
| ----------------- | ----------------------------------------------------------------- |
| Financial Data    | Incoming financial observations.                                  |
| Feature Values    | Input values used by the neural network.                          |
| Target Labels     | Corresponding training targets.                                   |
| Processing Status | Identifies records that have or have not been processed.          |
| Model Metadata    | Maintains information about saved model checkpoints and versions. |

### Database Integration

SQLAlchemy is used by the FastAPI backend to communicate with Microsoft SQL Server.

The database supports:

- Financial data storage.
- Training-data retrieval.
- Processing information management.
- Model checkpoint metadata management.
- Persistent application data.

---

## 💾 Model Checkpointing

Model checkpointing allows the application to save trained neural network parameters and reuse them in subsequent operations.

Instead of initializing a completely new model for every learning cycle, the application can load the latest saved checkpoint and continue updating the model, provided the model architecture and checkpoint format are compatible.

### Checkpoint Workflow

```text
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
          Load Model  Save Metadata
              |
              v
        Further Training
              |
              v
           Inference
```

### Checkpoint Details

| Property  | Description                               |
| --------- | ----------------------------------------- |
| File Name | `latest_cl_model.pt`                      |
| Framework | PyTorch                                   |
| Storage   | Local Filesystem                          |
| Purpose   | Stores trained neural network parameters. |
| Usage     | Subsequent training and model inference.  |

### Why Checkpointing Matters

- Preserves the latest saved model parameters.
- Avoids unnecessary model reinitialization.
- Supports continued model updates.
- Allows the saved model to be reused for inference.
- Supports model tracking when checkpoint metadata is maintained.

---

## 🖥️ Application Screenshots

The following sections are reserved for actual application screenshots.

Place your screenshots inside the `screenshots/` directory using the corresponding filenames.

### Main Dashboard



### Experience Replay



### Model Training



### Model Inference



---

## 🚀 Installation and Setup

Follow these steps to configure the project on your local machine.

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
cd Continual-Learning-Engine
```

Replace `YOUR_REPOSITORY_URL` with your actual repository URL.

### 2. Set Up the Backend

Navigate to the backend directory:

```bash
cd backend
```

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure the Database

1. Open SQL Server Management Studio.
2. Connect to your SQL Server instance.
3. Create or select the application database.
4. Configure the database connection string in the backend.
5. Ensure the required database tables are available.

**Security Recommendation:**

Store database credentials in environment variables or a local `.env` file.

Never commit database passwords, API keys, or other sensitive information to GitHub.

### 4. Set Up the Frontend

Open another terminal from the project root.

Navigate to the frontend directory:

```bash
cd frontend
```

Install the required frontend dependencies:

```bash
npm install
```

### 5. Configure Environment Variables

Create a `.env` file inside the backend directory and configure the required database settings according to your backend implementation.

Example:

```env
DATABASE_URL=YOUR_DATABASE_CONNECTION_STRING
```

Make sure the environment variable name matches the configuration used in your application.

Add `.env` to `.gitignore` to prevent credentials from being uploaded to GitHub.

---

## ▶️ Running the Application

The backend and frontend must be started in separate terminals.

### 1. Start the Backend

Navigate to the `backend` directory and activate the Python virtual environment.

Run:

```bash
uvicorn main:app --reload
```

This command assumes that the FastAPI application instance is named `app` and is defined inside `backend/main.py`.

**Backend URL:**

```text
http://127.0.0.1:8000
```

**FastAPI Interactive API Documentation:**

```text
http://127.0.0.1:8000/docs
```

### 2. Start the Frontend

Navigate to the `frontend` directory and execute:

```bash
npm run dev
```

Open the local URL displayed in the terminal to access the React dashboard.

---

## 📂 Project Structure

The following structure represents the intended organization of the application. Adjust it according to the actual files and directories in your repository.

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
├── .gitignore
├── .env.example
└── README.md
```

---

## 🧪 Core Concepts

| Concept                 | Explanation                                                                              |
| ----------------------- | ---------------------------------------------------------------------------------------- |
| Continual Learning      | Enables a model to learn from new information across multiple training stages.           |
| Catastrophic Forgetting | Loss of previously learned patterns while learning new information.                      |
| Experience Replay       | Stores selected historical examples and reuses them during later training.               |
| Incremental Training    | Updates an existing model using newly available observations.                            |
| Neural Network          | A computational model that learns patterns through connected layers and parameters.      |
| Model Checkpointing     | Saves model parameters so they can be loaded and reused.                                 |
| Model Inference         | Uses a trained model to generate predictions.                                            |
| REST API                | Enables communication between frontend and backend through HTTP requests.                |
| Background Processing   | Allows longer-running tasks to execute separately from regular application interactions. |

---

## 🎯 Project Objectives and Learning Outcomes

This project provides practical experience in developing a continual learning workflow and integrating machine learning functionality into a full-stack application.

### Project Objectives

- Develop an application that supports continual learning.
- Understand the challenge of catastrophic forgetting.
- Implement Experience Replay using PyTorch.
- Process incoming financial observations.
- Update an existing neural network through incremental training.
- Integrate machine learning functionality with FastAPI.
- Manage financial data using Microsoft SQL Server.
- Develop an interactive dashboard using React.
- Implement model checkpointing and inference workflows.

### Machine Learning and Deep Learning

- Understand continual learning and catastrophic forgetting.
- Implement Experience Replay for neural networks.
- Develop incremental training workflows using PyTorch.
- Work with neural network training and inference.
- Save and reuse model checkpoints.
- Understand the importance of historical data during model updates.

### Backend and Database Development

- Develop REST APIs using FastAPI.
- Manage incoming data through backend services.
- Integrate machine learning models with backend applications.
- Work with Microsoft SQL Server and SQLAlchemy.
- Maintain model-related metadata.
- Manage persistent financial data.

### Frontend and Software Engineering

- Develop interactive dashboards using React.
- Style application interfaces with Tailwind CSS.
- Communicate with backend APIs using Axios.
- Design a modular application architecture.
- Integrate frontend, backend, database, and machine learning components.

---

## 🔮 Future Enhancements

The following features represent potential improvements and are not presented as currently implemented functionality.

### Machine Learning Improvements

- [ ] **Elastic Weight Consolidation (EWC):** Introduce another continual learning technique for comparison.
- [ ] **Advanced Replay Sampling:** Experiment with different historical sample selection strategies.
- [ ] **Configurable Memory Capacity:** Allow the replay buffer size to be configured.
- [ ] **Forgetting Evaluation:** Measure performance changes on previously learned data.
- [ ] **Model Performance Comparison:** Compare model performance before and after incremental training.
- [ ] **Multiple Data Streams:** Support additional data sources and prediction tasks.

### Model Management

- [ ] **Model Version History:** Track and restore previous model checkpoints.
- [ ] **Training History:** Store information about previous training sessions.
- [ ] **Configurable Training:** Allow users to configure batch size and other training parameters.
- [ ] **Training Job Management:** Improve visibility into background training operations.
- [ ] **Model Evaluation:** Evaluate predictions using a separate historical test dataset.
- [ ] **Checkpoint Recovery:** Restore previous model states when an updated model performs poorly.

### Dashboard Improvements

- [ ] **Training Visualization:** Display training progress and metrics.
- [ ] **Performance Analytics:** Provide detailed model performance reports.
- [ ] **Replay Memory Monitoring:** Display the number of stored historical samples.
- [ ] **Model Comparison Dashboard:** Compare different model versions.
- [ ] **Live Monitoring:** Display training and inference updates as they become available.

---

## 👨‍💻 Project Information

**Continual Learning Engine** demonstrates how a neural network can learn from incoming financial observations while reducing the risk of catastrophic forgetting.

By combining Experience Replay, PyTorch, FastAPI, React, and Microsoft SQL Server, the project explores the integration of continual learning techniques into a full-stack machine learning application.

| Detail                  | Description               |
| ----------------------- | ------------------------- |
| Project Name            | Continual Learning Engine |
| Category                | AI / Machine Learning     |
| Programming Language    | Python                    |
| Deep Learning Framework | PyTorch                   |
| Backend                 | FastAPI                   |
| Frontend                | React                     |
| Styling                 | Tailwind CSS              |
| Database                | Microsoft SQL Server      |
| Database Integration    | SQLAlchemy                |
| HTTP Client             | Axios                     |
| Learning Technique      | Experience Replay         |
| Model Checkpoint        | `latest_cl_model.pt`      |
| Application Domain      | Financial Data Streams    |

---

\<p align="center">
&#x20; \<strong>🧠 Learn Continuously. Adapt Incrementally.\</strong>
&#x20; \<br>\<br>
&#x20; Building neural networks that learn from new data while revisiting the past.
&#x20; \<br>\<br>
&#x20; \<strong>Built with Python, PyTorch, FastAPI, React, and Microsoft SQL Server.\</strong>
\</p>
