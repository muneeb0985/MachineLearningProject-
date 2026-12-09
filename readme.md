# 🧠 Continual Learning Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![SQL Server](https://img.shields.io/badge/Microsoft%20SQL%20Server-Database-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-Styling-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)

### An Incremental Learning System Powered by Experience Replay

A desktop-based Continual Learning application that enables neural networks to learn from incoming financial data streams while retaining previously learned patterns through an Experience Replay Memory Buffer.

Built using PyTorch, FastAPI, React, and Microsoft SQL Server.

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Core Features](#-core-features)
- [Experience Replay Mechanism](#-experience-replay-mechanism)
- [System Architecture](#-system-architecture)
- [Continual Learning Workflow](#-continual-learning-workflow)
- [Technology Stack](#-technology-stack)
- [Database Design](#-database-design)
- [Model Checkpointing](#-model-checkpointing)
- [Application Screenshots](#-application-screenshots)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#-running-the-application)
- [Project Structure](#-project-structure)
- [Technical Concepts](#-technical-concepts)
- [Future Enhancements](#-future-enhancements)
- [About the Project](#-about-the-project)

---

## 📖 Overview

The **Continual Learning Engine** is a desktop application designed to demonstrate how machine learning models can continuously learn from new data without requiring complete retraining every time new observations become available.

Traditional machine learning models are generally trained on fixed datasets. When new data arrives, updating a model using only recent observations can cause it to lose patterns learned during previous training stages.

This problem is known as **Catastrophic Forgetting**.

To address this challenge, the application implements an **Experience Replay Memory Buffer** using PyTorch.

Instead of training exclusively on newly received data, the system combines new observations with selected historical examples. This allows the neural network to revisit previously learned information while adapting to incoming data.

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

### Application Components

| Component | Responsibility |
|---|---|
| React | Interactive desktop dashboard and frontend |
| FastAPI | Backend API and application coordination |
| PyTorch | Neural network training and inference |
| Experience Replay | Retention of previously learned examples |
| Microsoft SQL Server | Persistent storage for streaming data and model metadata |
| SQLAlchemy | Database interaction |
| Axios | Frontend and backend communication |

**Main Objective:** Build a system that adapts to evolving data streams while reducing the impact of catastrophic forgetting.

---

## ⚠️ Problem Statement

### Understanding Catastrophic Forgetting

Catastrophic forgetting is a major challenge in machine learning.

It occurs when a neural network learns new information but loses some of the knowledge it acquired during previous training.

Consider a financial prediction model that initially learns patterns from historical observations.

Later, new financial data becomes available. If the model is updated using only the latest observations, it may become better at recognizing new patterns but worse at recognizing older ones.

This creates a problem when a model needs to learn continuously.

### Traditional Training vs. Continual Learning

| Traditional Training | Continual Learning with Experience Replay |
|---|---|
| Usually works with a fixed training dataset. | Learns from continuously arriving data. |
| May require retraining when new data becomes available. | Updates an existing model incrementally. |
| Can require repeated access to historical data. | Retains selected historical examples in memory. |
| New training may overwrite previously learned patterns. | Replay helps reduce the impact of forgetting. |

### 💡 Proposed Solution

This project uses **Experience Replay** to combine two types of training data.

**1. New Data**

- Recently received observations from the financial data stream.
- Contains new patterns that the model needs to learn.
- Helps the model adapt to incoming information.

**2. Replay Memory**

- Contains selected historical training examples.
- Retains information from previous learning stages.
- Allows the model to revisit previously learned patterns.

The neural network trains using both datasets, helping it learn new information while maintaining knowledge from previous observations.

> **Note:** Experience Replay helps reduce catastrophic forgetting, but it does not guarantee that all previously learned knowledge will be preserved.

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

The Experience Replay Memory Buffer is the central component of the Continual Learning Engine.

It helps the model retain previously learned information while processing new observations.

**Capabilities:**

- Retain selected historical training examples.
- Combine previous examples with newly received observations.
- Reuse historical samples during incremental training.
- Reduce the impact of catastrophic forgetting.

### 3. Incremental Model Training

The application uses PyTorch to update an existing neural network using new and historical observations.

**Training process:**

- Retrieve unlearned streaming records.
- Fetch previously retained replay samples.
- Prepare and combine the training data.
- Update neural network parameters.
- Save the updated model checkpoint.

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

**Dashboard functionality:**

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
