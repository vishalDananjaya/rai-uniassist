from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import uvicorn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_MODEL_NAME = "rai"

class ChatRequest(BaseModel):
    message: str
    model: str
    temperature: float = 0.35
    use_handbook_rag: bool = True
    knowledge_files: list[str] = []

def ask_ollama_rai(prompt: str, temperature: float = 0.35) -> str:
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": OLLAMA_MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature
                }
            },
            timeout=120
        )
        response.raise_for_status()
        return response.json().get("response", "No response generated.")
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama. Make sure Ollama is running (`ollama serve`)."
    except Exception as e:
        return f"Error talking to Ollama: {str(e)}"

@app.post("/api/university-ai/chat")
async def chat_endpoint(req: ChatRequest):
    answer = ask_ollama_rai(req.message, req.temperature)
    return {"answer": answer}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
