import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Initialize Groq client
try:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {e}")
    raise

app = FastAPI(
    title="AI Chatbot API",
    description="A smart AI chatbot powered by Groq",
    version="1.0.0"
)

# Allow frontend to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

class ChatRequest(BaseModel):
    message: str
    chat_id: Optional[str] = None

class ChatResponse(BaseModel):
    reply: str
    chat_id: str

# Store conversation history per chat session
chat_sessions: Dict[str, List[Dict]] = {}

# Improved system prompt
SYSTEM_PROMPT = """You are a helpful, friendly, and intelligent AI assistant. 

Guidelines:
- Provide clear, accurate, and well-structured responses
- Use proper formatting with numbered lists when appropriate
- Be concise but comprehensive
- If you don't know something, admit it honestly
- Be conversational and engaging
- Use examples to clarify complex topics
- Break down information into digestible parts
- Adapt your language to the user's level of understanding

Your goal is to be helpful, informative, and easy to understand."""

def get_or_create_session(chat_id: Optional[str] = None) -> tuple:
    """Get existing chat session or create a new one"""
    if chat_id and chat_id in chat_sessions:
        return chat_id, chat_sessions[chat_id]
    else:
        # Create new session
        import uuid
        new_chat_id = str(uuid.uuid4())
        chat_sessions[new_chat_id] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        return new_chat_id, chat_sessions[new_chat_id]

@app.get("/")
def read_root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "AI Chatbot API is running",
        "version": "1.0.0"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(data: ChatRequest):
    """
    Chat endpoint that maintains conversation context per session
    """
    try:
        # Get or create chat session
        chat_id, messages = get_or_create_session(data.chat_id)
        
        # Validate input
        if not data.message or len(data.message.strip()) == 0:
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        if len(data.message) > 5000:
            raise HTTPException(status_code=400, detail="Message too long (max 5000 characters)")
        
        # Add user message to history
        user_msg = data.message.strip()
        messages.append({"role": "user", "content": user_msg})
        
        logger.info(f"Chat {chat_id[:8]}... - User: {user_msg[:50]}...")
        
        # Get AI response with improved parameters
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.7,  # Balanced creativity
            max_tokens=1024,  # Allow longer responses
            top_p=0.9,
            frequency_penalty=0.1,  # Reduce repetition
            presence_penalty=0.1
        )
        
        # Extract reply
        reply = response.choices[0].message.content
        
        # Add assistant reply to history
        messages.append({"role": "assistant", "content": reply})
        
        # Limit conversation history to last 20 messages (+ system prompt)
        if len(messages) > 21:
            messages[:] = [messages[0]] + messages[-20:]
        
        logger.info(f"Chat {chat_id[:8]}... - Bot: {reply[:50]}...")
        
        return ChatResponse(reply=reply, chat_id=chat_id)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your request: {str(e)}"
        )

@app.post("/chat/reset")
async def reset_chat(chat_id: str):
    """Reset a specific chat session"""
    if chat_id in chat_sessions:
        del chat_sessions[chat_id]
        return {"message": "Chat session reset successfully"}
    return {"message": "Chat session not found"}

@app.get("/chat/sessions")
async def get_active_sessions():
    """Get count of active chat sessions"""
    return {
        "active_sessions": len(chat_sessions),
        "session_ids": list(chat_sessions.keys())
    }

@app.delete("/chat/sessions")
async def clear_all_sessions():
    """Clear all chat sessions (admin endpoint)"""
    chat_sessions.clear()
    return {"message": "All chat sessions cleared"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
