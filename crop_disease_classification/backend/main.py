from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from PIL import Image
import io
import torch
import json
import requests
import os
from typing import Optional
from dotenv import load_dotenv
from torchvision import models, transforms
from fastapi.middleware.cors import CORSMiddleware

from database import init_db, login_user, save_chat, get_chat_history, rename_chat, delete_chat

# -------------------------------
# LOAD ENV
# -------------------------------
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OLLAMA_URL = os.getenv("OLLAMA_URL")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")

# -------------------------------
# INIT APP + DB
# -------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

# -------------------------------
# MODELS
# -------------------------------
class LoginRequest(BaseModel):
    username: str
    password: str

class ChatRequest(BaseModel):
    message: str
    username: str = "admin"
    history: list[dict] = []   # [{"role": "user"|"assistant", "content": "..."}]

class RenameRequest(BaseModel):
    session_id: str
    new_name: str

class DeleteRequest(BaseModel):
    session_id: str

# -------------------------------
# LOAD DATA
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
jsonl_path = os.path.join(BASE_DIR, "disease_Knowledge.jsonl")

disease_map = {}

with open(jsonl_path, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        disease_map[obj["model_label"]] = obj

class_names = list(disease_map.keys())

# -------------------------------
# LOAD MODEL
# -------------------------------
model_path = os.path.join(BASE_DIR, "best_disease_model.pth")

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# -------------------------------
# PREDICT FUNCTION
# -------------------------------
def predict(image):
    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)
        _, pred = torch.max(probs, 1)

    label = class_names[pred.item()]
    confidence = probs[0][pred.item()].item()

    return label, confidence

# -------------------------------
# LLM FUNCTION (with history)
# -------------------------------
def call_llm(prompt: str, history: list[dict] = []):
    """
    history: list of {"role": "user"|"assistant", "content": "..."}
    The prompt is appended as the latest user message.
    """
    try:
        if LLM_PROVIDER == "openrouter":
            # Build messages: system + history + current prompt
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert agricultural assistant. Use the conversation history to give context-aware answers."
                }
            ]
            # Append prior turns
            for turn in history:
                messages.append({"role": turn["role"], "content": turn["content"]})
            # Append current user prompt
            messages.append({"role": "user", "content": prompt})

            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "openai/gpt-oss-120b:free",
                    "messages": messages
                }
            )
            return response.json()["choices"][0]["message"]["content"]

        elif LLM_PROVIDER == "ollama":
            # Build a single prompt string with history for Ollama
            history_text = ""
            for turn in history:
                role_label = "User" if turn["role"] == "user" else "Assistant"
                history_text += f"{role_label}: {turn['content']}\n"

            full_prompt = history_text + f"User: {prompt}\nAssistant:"

            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": "llama3",
                    "prompt": full_prompt,
                    "stream": False
                }
            )
            return response.json()["response"]

    except Exception as e:
        return f"LLM Error: {str(e)}"

    return "LLM not configured"

# -------------------------------
# AUTH
# -------------------------------
@app.post("/login")
def login(data: LoginRequest):
    return login_user(data.username.strip(), data.password.strip())

@app.post("/logout")
def logout():
    return {"success": True}

# -------------------------------
# PREDICT (IMAGE + optional text)
# Now accepts multipart/form-data with optional username and message fields
# -------------------------------
@app.post("/predict")
async def predict_leaf(
    file: UploadFile = File(...),
    username: str = Form(default="admin"),
    message: Optional[str] = Form(default=None),
    history: Optional[str] = Form(default="[]")   # JSON string of history array
):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    label, confidence = predict(image)
    data = disease_map.get(label)

    if not data:
        return {"error": "Unknown prediction"}

    plant = data["plant"]
    disease = data["disease"]
    solution = data["solution"]

    # Parse history from JSON string
    try:
        history_list = json.loads(history) if history else []
    except Exception:
        history_list = []

    if data["issue_type"] == "healthy":
        # If user also typed a message alongside the image, answer it in context
        if message and message.strip():
            prompt = f"""
The plant in the uploaded image is {plant} and it is healthy (confidence: {confidence:.2%}).

The user also asks: {message.strip()}

Answer their question in context of this healthy {plant} plant.
"""
            response_text = call_llm(prompt, history_list)
        else:
            response_text = f"The {plant} plant is healthy. No treatment required."
    else:
        base_prompt = f"""
Plant: {plant}
Disease: {disease}
Confidence: {confidence:.2%}
Solution: {solution}

Explain clearly and give treatment advice.
"""
        # If user typed an extra message, append it
        if message and message.strip():
            base_prompt += f"\nThe user also asks: {message.strip()}"

        response_text = call_llm(base_prompt, history_list)

    save_chat(username, f"[Image] {plant} - {disease}" + (f" | {message}" if message else ""), response_text)

    return {
        "plant": plant,
        "disease": disease,
        "confidence": confidence,
        "response": response_text
    }

# -------------------------------
# CHAT (TEXT ONLY) — now with history
# -------------------------------
@app.post("/chat")
def chat(data: ChatRequest):

    prompt = f"""You are an agricultural expert.

Question: {data.message}

Answer clearly and practically."""

    answer = call_llm(prompt, data.history)

    save_chat(data.username, data.message, answer)

    return {"response": answer}

# -------------------------------
# RENAME CHAT SESSION
# -------------------------------
@app.post("/rename")
def rename_session(data: RenameRequest):
    return rename_chat(data.session_id, data.new_name)

# -------------------------------
# DELETE CHAT SESSION
# -------------------------------
@app.post("/delete")
def delete_session(data: DeleteRequest):
    return delete_chat(data.session_id)

# -------------------------------
# HISTORY
# -------------------------------
@app.get("/history")
def history(username: str = "admin"):
    return get_chat_history(username)
