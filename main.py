import uvicorn
import os
from dotenv import load_dotenv

# Load env variables BEFORE importing other local modules that might use them
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes import github, monitor

app = FastAPI(title="GitHub Agent API")

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(github.router, prefix="/github", tags=["GitHub"])
app.include_router(monitor.router, prefix="/monitor", tags=["Monitor"])

@app.on_event("startup")
async def startup_check():
    token = os.getenv("GITHUB_TOKEN")
    groq_key = os.getenv("GROQ_API_KEY")
    if not token or token == "your_github_token_here" or token.strip() == "":
        print("WARNING: GITHUB_TOKEN not set! API calls will be rate-limited or fail.")
    else:
        print("SUCCESS: GITHUB_TOKEN detected")
        
    if not groq_key or groq_key == "your_groq_key_here" or groq_key.strip() == "":
        print("WARNING: GROQ_API_KEY not set! AI features will fail.")
    else:
        print("SUCCESS: GROQ_API_KEY detected")
        
    print("Backend started successfully!")

@app.get("/")
async def health_check():
    return {"status": "ok", "message": "GitHub Agent Backend is running"}

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
