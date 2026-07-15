# 🌱 Crop Disease Classification & AI Farming Assistant

> An AI-powered web application that identifies crop diseases from leaf images using Deep Learning and provides intelligent farming guidance through an integrated AI chatbot.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green.svg)
![React](https://img.shields.io/badge/React-Frontend-61DAFB.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

# 📖 Overview

Crop Disease Classification is a full-stack AI application designed to help farmers and agriculture enthusiasts identify plant diseases by uploading images of crop leaves.

The application uses a **ResNet-18 Deep Learning model** trained for disease classification and combines it with an AI-powered chatbot that provides disease explanations, prevention methods, treatment recommendations, and farming guidance.

---

# ✨ Features

## 🌿 Disease Detection

- Upload crop leaf images
- AI-based disease prediction
- Confidence score for predictions
- Fast image processing

## 🤖 AI Farming Assistant

- Disease explanation
- Prevention methods
- Treatment recommendations
- Farming best practices
- Context-aware conversation
- Chat history support

## 👤 User Management

- Secure login system
- Chat session management
- Rename chat sessions
- Delete chat history

## ⚡ Modern Web Application

- Responsive React UI
- FastAPI REST APIs
- SQLite database
- Cross-Origin Resource Sharing (CORS)
- RESTful architecture

---

# 🛠 Tech Stack

## Frontend

- React 19
- Vite
- React Router
- Axios
- React Markdown
- React Icons

## Backend

- FastAPI
- Python
- PyTorch
- TorchVision
- Pillow (PIL)
- SQLite
- Pydantic

## AI & Machine Learning

- ResNet-18
- Deep Learning
- Image Classification
- Transfer Learning

## Database

- SQLite

## AI Integration

- OpenRouter API
- Ollama (Local LLM Support)

---

# 📂 Project Structure

```
crop_disease_classification
│
├── backend
│   ├── main.py
│   ├── database.py
│   ├── best_disease_model.pth
│   ├── disease_class_names.json
│   ├── disease_knowledge.jsonl
│   ├── database.db
│   └── ...
│
├── frontend
│   └── Emerging5
│       ├── src
│       ├── public
│       ├── package.json
│       └── ...
│
└── README.md
```

---

# 🧠 Machine Learning Model

The project uses a **ResNet-18 Convolutional Neural Network** for image classification.

### Model Workflow

```
Leaf Image
      │
      ▼
Image Preprocessing
      │
      ▼
ResNet18 Model
      │
      ▼
Disease Prediction
      │
      ▼
Confidence Score
      │
      ▼
AI Chatbot Recommendation
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/crop_disease_classification.git

cd crop_disease_classification
```

---

# Backend Setup

## Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Create Environment File

Create a `.env` file inside the backend folder.

```env
OPENROUTER_API_KEY=your_api_key

OLLAMA_URL=http://localhost:11434

LLM_PROVIDER=openrouter
```

---

## Start Backend

```bash
uvicorn main:app --reload
```

Backend runs on

```
http://localhost:8000
```

---

# Frontend Setup

Navigate to frontend.

```bash
cd frontend/Emerging5
```

Install dependencies.

```bash
npm install
```

Run development server.

```bash
npm run dev
```

Frontend runs on

```
http://localhost:5173
```

---

# API Endpoints

## Authentication

| Method | Endpoint | Description |
|---------|----------|-------------|
| POST | `/login` | User Login |

---

## Disease Prediction

| Method | Endpoint | Description |
|---------|----------|-------------|
| POST | `/predict` | Upload leaf image and predict disease |

---

## AI Chat

| Method | Endpoint | Description |
|---------|----------|-------------|
| POST | `/chat` | Ask farming-related questions |

---

## Chat Management

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/history` | Get chat history |
| POST | `/rename` | Rename chat |
| POST | `/delete` | Delete chat |

---

# 📸 Application Workflow

```
User Uploads Leaf Image
            │
            ▼
     Image Processing
            │
            ▼
      ResNet18 Model
            │
            ▼
 Disease Classification
            │
            ▼
 Disease Information
            │
            ▼
     AI Farming Assistant
            │
            ▼
 Prevention & Treatment
```

---

# 💡 Key Highlights

- Deep Learning based Disease Classification
- FastAPI REST Backend
- React Modern Frontend
- AI Chatbot Integration
- SQLite Database
- Session-based Chat History
- Clean UI
- Modular Project Structure
- Easy Deployment

---

# Future Improvements

- Support more crop species
- Multi-language chatbot
- Weather-based recommendations
- Fertilizer recommendation system
- Mobile application
- Cloud deployment
- User registration
- Disease severity estimation
- Real-time camera prediction

---


# License

This project is licensed under the MIT License.

---

# Author

**Jitarth Vaishnav**

GitHub: https://github.com/jitarth45

LinkedIn: https://www.linkedin.com/in/jitarth-vaishnav-89613b281/

---
