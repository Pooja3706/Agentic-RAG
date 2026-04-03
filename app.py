# Debug logging
import threading
import logging
import time
import os
import requests
import tempfile
import re
import asyncio
import uuid
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict

cred_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
logging.info(f"Credential file exists: {os.path.exists(cred_path) if cred_path else 'No credential path set'}")

# --- Third-party imports ---
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import uvicorn
from dotenv import load_dotenv

# --- Vertex AI and LangChain specific imports ---
import vertexai
from vertexai.generative_models import GenerativeModel, Part
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader, UnstructuredEmailLoader
from langchain_core.documents import Document as LangchainDocument

# --- Groq imports ---
from groq import Groq
from langchain_groq import ChatGroq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# --- Global state & Rate Limiting ---
LLM_CALLS = []
LLM_LIMIT = 1800
LLM_LOCK = threading.Lock()

# --- Session Management ---
SESSIONS: Dict[str, Dict[str, Any]] = {}
SESSION_LOCK = threading.Lock()

# --- AI Provider Configuration ---
DEFAULT_PROVIDER = "groq"  # Options: "vertex", "groq"
GROQ_MODELS = {
    "llama-3.1-70b": "llama-3.1-70b-versatile",
    "llama-3.1-8b": "llama-3.1-8b-instant",
    "llama-3.2-90b": "llama-3.2-90b-text-preview",
    "mixtral-8x7b": "mixtral-8x7b-32768",
    "gemma-2-9b": "gemma-2-9b-it",
    "deepseek-r1": "deepseek-r1-distill-llama-70b"
}
VERTEX_MODEL = "gemini-2.5-pro"

@dataclass
class ChatMessage:
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    sources: List[Dict] = field(default_factory=list)

@dataclass
class Session:
    session_id: str
    created_at: str
    documents: List[Dict] = field(default_factory=list)
    chat_history: List[ChatMessage] = field(default_factory=list)
    vectorstore: Any = None
    document_summary: Optional[str] = None

def clean_old_calls():
    now = time.time()
    with LLM_LOCK:
        while LLM_CALLS and now - LLM_CALLS[0] > 60:
            LLM_CALLS.pop(0)
    logging.debug(f"[RateLimiter] Cleaned old calls. Current count: {len(LLM_CALLS)}")

async def wait_for_llm_slot():
    while True:
        clean_old_calls()
        with LLM_LOCK:
            if len(LLM_CALLS) < LLM_LIMIT:
                LLM_CALLS.append(time.time())
                logging.info(f"[RateLimiter] LLM call allowed. Total in last 60s: {len(LLM_CALLS)}")
                break
            else:
                logging.warning(f"[RateLimiter] LLM rate limit hit. Waiting. Current: {len(LLM_CALLS)}/{LLM_LIMIT}")
        await asyncio.sleep(1)

# --- FastAPI App Initialization ---
load_dotenv()
ml_models = {}

app = FastAPI(
    title="DocuMind AI - Document Intelligence Platform",
    description="AI-powered document analysis, Q&A, and summarization API",
    version="2.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    # --- Initialize Embeddings (Google AI) ---
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY must be set in your .env file for embeddings.")
    
    embedding_model_name = "models/embedding-001"
    ml_models["embeddings"] = GoogleGenerativeAIEmbeddings(
        model=embedding_model_name,
        google_api_key=GOOGLE_API_KEY
    )
    logging.info(f"[Startup] Loaded Google AI Embeddings model: {embedding_model_name}")

    # --- Initialize AI Providers ---
    provider = os.getenv("AI_PROVIDER", DEFAULT_PROVIDER)
    ml_models["ai_provider"] = provider
    logging.info(f"[Startup] AI Provider: {provider}")

    # Initialize Vertex AI (if configured)
    GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
    GCP_REGION = os.getenv("GCP_REGION")
    if GCP_PROJECT_ID and GCP_REGION:
        try:
            vertexai.init(project=GCP_PROJECT_ID, location=GCP_REGION)
            ml_models["vertex_model"] = GenerativeModel(VERTEX_MODEL)
            logging.info(f"[Startup] Vertex AI initialized with model: {VERTEX_MODEL}")
        except Exception as e:
            logging.warning(f"[Startup] Could not initialize Vertex AI: {e}")
    else:
        logging.warning("[Startup] GCP_PROJECT_ID or GCP_REGION not set - Vertex AI unavailable")

    # Initialize Groq (if configured)
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if GROQ_API_KEY:
        try:
            # Initialize Groq client
            ml_models["groq_client"] = Groq(api_key=GROQ_API_KEY)
            
            # Initialize LangChain Groq with default model
            default_groq_model = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
            ml_models["groq_model"] = ChatGroq(
                api_key=GROQ_API_KEY,
                model_name=default_groq_model,
                temperature=0.2,
                max_tokens=2048
            )
            logging.info(f"[Startup] Groq initialized with model: {default_groq_model}")
        except Exception as e:
            logging.error(f"[Startup] Could not initialize Groq: {e}")
    else:
        logging.warning("[Startup] GROQ_API_KEY not set - Groq unavailable")

    # System prompts
    ml_models["qa_system_prompt"] = (
        "You are DocuMind AI, a professional document analysis assistant. "
        "Use ONLY the provided context from the documents to answer questions accurately and precisely. "
        "If the answer is not found in the context, state clearly that the information is not available. "
        "Provide concise, well-structured answers. Use bullet points for lists when appropriate. "
        "Always cite specific document sources when providing information."
    )
    
    ml_models["summary_system_prompt"] = (
        "You are DocuMind AI, a professional document summarization expert. "
        "Create comprehensive yet concise summaries that capture the key points, main arguments, "
        "and important details from the provided documents. Structure the summary with clear sections "
        "including: Executive Summary, Key Points, Important Details, and Conclusions."
    )
    
    ml_models["analysis_system_prompt"] = (
        "You are DocuMind AI, a document analysis expert. Analyze the provided documents and identify: "
        "key themes, sentiment, important entities (people, organizations, dates), "
        "action items, and potential risks or opportunities. Present findings in a structured format."
    )
    
    logging.info("[Startup] All models and prompts loaded successfully!")
    
# --- Pydantic Models ---
class QARequest(BaseModel):
    documents: str
    questions: List[str]

class QAResponse(BaseModel):
    answers: List[str]

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    response: str
    sources: List[Dict] = []

class SummaryRequest(BaseModel):
    session_id: str
    focus_areas: Optional[List[str]] = None

class AnalysisRequest(BaseModel):
    session_id: str
    analysis_type: str = "comprehensive"  # comprehensive, entities, sentiment, themes

class ProviderConfigRequest(BaseModel):
    provider: str = "groq"  # "vertex" or "groq"
    model: Optional[str] = None

class ProviderInfo(BaseModel):
    current_provider: str
    available_providers: List[str]
    groq_models: Dict[str, str]
    vertex_model: str

# --- Helper Functions ---
def download_file(url):
    resp = requests.get(url)
    resp.raise_for_status()
    path = requests.utils.urlparse(url).path
    suffix = os.path.splitext(path)[1][1:].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
        tmp.write(resp.content)
        return tmp.name, suffix

def load_document_by_ext(file_path, ext):
    if ext == "pdf":
        loader = PyMuPDFLoader(file_path)
    elif ext == "docx":
        loader = Docx2txtLoader(file_path)
    elif ext == "eml":
        loader = UnstructuredEmailLoader(file_path)
    elif ext == "txt":
        # Handle txt files manually
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        return [LangchainDocument(page_content=content, metadata={"source": file_path})]
    else:
        raise ValueError(f"Unsupported file type: {ext}. Only PDF, DOCX, EML, and TXT are supported.")
    return loader.load()

async def process_documents_to_vectorstore(file_paths: List[tuple], session_id: str):
    """Process multiple documents and create a vectorstore."""
    all_splits = []
    doc_info = []
    
    for file_path, ext, original_name in file_paths:
        try:
            documents = load_document_by_ext(file_path, ext)
            doc_info.append({
                "filename": original_name,
                "pages": len(documents),
                "type": ext.upper()
            })
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
            splits = text_splitter.split_documents(documents)
            all_splits.extend(splits)
            
            os.remove(file_path)
        except Exception as e:
            logging.error(f"Error processing {original_name}: {e}")
            continue
    
    if not all_splits:
        raise ValueError("No documents could be processed")
    
    # Create vectorstore
    vectorstore = await asyncio.to_thread(
        FAISS.from_documents, all_splits, ml_models["embeddings"]
    )
    
    return vectorstore, doc_info, len(all_splits)

# --- AI Provider Abstraction ---
async def generate_text_with_provider(
    prompt: str,
    system_prompt: str,
    provider: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048
) -> str:
    """Generate text using the configured AI provider (Vertex AI or Groq)."""
    
    provider = provider or ml_models.get("ai_provider", "groq")
    
    if provider == "groq" and ml_models.get("groq_model"):
        # Use Groq
        try:
            groq_model = ml_models["groq_model"]
            
            # Build messages for Groq
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            response = await asyncio.to_thread(
                groq_model.invoke,
                messages
            )
            
            return response.content
        except Exception as e:
            logging.error(f"[Groq] Error generating text: {e}")
            # Fallback to Vertex if available
            if ml_models.get("vertex_model"):
                provider = "vertex"
            else:
                raise e
    
    if provider == "vertex" and ml_models.get("vertex_model"):
        # Use Vertex AI
        await wait_for_llm_slot()
        
        model: GenerativeModel = ml_models["vertex_model"]
        prompt_parts = [system_prompt, "\n\n", prompt]
        
        response = await model.generate_content_async(
            prompt_parts,
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
        
        return response.text.strip()
    
    raise RuntimeError(f"No AI provider available. Requested: {provider}")

def get_available_models() -> Dict:
    """Get information about available AI providers and models."""
    providers = []
    
    if ml_models.get("groq_model"):
        providers.append("groq")
    if ml_models.get("vertex_model"):
        providers.append("vertex")
    
    return {
        "current_provider": ml_models.get("ai_provider", "unknown"),
        "available_providers": providers,
        "groq_models": GROQ_MODELS,
        "vertex_model": VERTEX_MODEL,
        "current_groq_model": os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
    }

def switch_ai_provider(provider: str, model: Optional[str] = None) -> bool:
    """Switch between AI providers and optionally change model."""
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    
    if provider == "groq":
        if not GROQ_API_KEY:
            return False
        try:
            model_name = model or os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
            ml_models["groq_model"] = ChatGroq(
                api_key=GROQ_API_KEY,
                model_name=model_name,
                temperature=0.2,
                max_tokens=2048
            )
            ml_models["ai_provider"] = "groq"
            logging.info(f"[Provider] Switched to Groq with model: {model_name}")
            return True
        except Exception as e:
            logging.error(f"[Provider] Failed to switch to Groq: {e}")
            return False
    
    elif provider == "vertex":
        if not ml_models.get("vertex_model"):
            return False
        ml_models["ai_provider"] = "vertex"
        logging.info("[Provider] Switched to Vertex AI")
        return True
    
    return False

async def generate_summary(vectorstore: FAISS, focus_areas: Optional[List[str]] = None):
    """Generate a comprehensive summary of documents."""
    # Retrieve representative chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    docs = await asyncio.to_thread(retriever.get_relevant_documents, "key information summary overview")
    
    context_str = "\n\n".join([f"Content: {doc.page_content}" for doc in docs])
    
    focus_text = ""
    if focus_areas:
        focus_text = f"Focus on these areas: {', '.join(focus_areas)}. "
    
    prompt = f"""{focus_text}DOCUMENT CONTENT:
{context_str}

Please provide a comprehensive summary following the structure outlined in the system prompt."""
    
    return await generate_text_with_provider(
        prompt=prompt,
        system_prompt=ml_models["summary_system_prompt"],
        temperature=0.2,
        max_tokens=2048
    )

async def generate_analysis(vectorstore: FAISS, analysis_type: str):
    """Generate document analysis based on type."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    
    if analysis_type == "entities":
        query = "people names organizations companies dates locations important entities"
        system_override = "Extract and list all important entities (people, organizations, dates, locations) from the documents."
    elif analysis_type == "sentiment":
        query = "positive negative tone sentiment attitude opinion emotion"
        system_override = "Analyze the overall sentiment and tone of the documents. Is it positive, negative, or neutral?"
    elif analysis_type == "themes":
        query = "main topics themes subject matter key concepts categories"
        system_override = "Identify and describe the main themes and topics present in the documents."
    else:
        query = "comprehensive analysis key information overview"
        system_override = ml_models["analysis_system_prompt"]
    
    docs = await asyncio.to_thread(retriever.get_relevant_documents, query)
    context_str = "\n\n".join([f"Content: {doc.page_content}" for doc in docs])
    
    prompt = f"""DOCUMENT CONTENT:
{context_str}

Provide a {analysis_type} analysis of the documents."""
    
    return await generate_text_with_provider(
        prompt=prompt,
        system_prompt=system_override,
        temperature=0.3,
        max_tokens=2048
    )

# --- API Endpoints ---

@app.get("/")
def read_root():
    return {
        "name": "DocuMind AI",
        "version": "2.0.0",
        "description": "AI-powered Document Intelligence Platform",
        "endpoints": {
            "health": "/health",
            "provider": "/api/v1/provider",
            "upload": "/api/v1/documents/upload",
            "chat": "/api/v1/chat",
            "sessions": "/api/v1/sessions",
            "summarize": "/api/v1/documents/summarize",
            "analyze": "/api/v1/documents/analyze"
        }
    }

@app.get("/api/v1/provider")
def get_provider_info():
    """Get current AI provider and available models."""
    return get_available_models()

@app.post("/api/v1/provider")
def set_provider(config: ProviderConfigRequest):
    """Switch AI provider or model."""
    success = switch_ai_provider(config.provider, config.model)
    if success:
        return {"message": f"Switched to {config.provider}", "config": get_available_models()}
    else:
        raise HTTPException(status_code=400, detail=f"Failed to switch to {config.provider}")

@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat(), "provider": ml_models.get("ai_provider", "unknown")}

@app.post("/api/v1/sessions")
async def create_session():
    """Create a new chat session."""
    session_id = str(uuid.uuid4())
    session = Session(
        session_id=session_id,
        created_at=datetime.now().isoformat()
    )
    
    with SESSION_LOCK:
        SESSIONS[session_id] = session
    
    return {"session_id": session_id, "created_at": session.created_at}

@app.get("/api/v1/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session details."""
    with SESSION_LOCK:
        if session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        session = SESSIONS[session_id]
    
    return SessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        document_count=len(session.documents),
        message_count=len(session.chat_history),
        has_summary=session.document_summary is not None
    )

@app.delete("/api/v1/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and free resources."""
    with SESSION_LOCK:
        if session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        del SESSIONS[session_id]
    
    return {"message": "Session deleted successfully"}

@app.post("/api/v1/documents/upload")
async def upload_documents(
    session_id: str = Form(...),
    files: List[UploadFile] = File(...)
):
    """Upload documents to a session."""
    logging.info(f"[Upload] Session: {session_id}, Files: {len(files)}")
    
    with SESSION_LOCK:
        if session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        session = SESSIONS[session_id]
    
    file_paths = []
    for file in files:
        ext = file.filename.split('.')[-1].lower()
        if ext not in ['pdf', 'docx', 'eml', 'txt']:
            continue
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            content = await file.read()
            tmp.write(content)
            file_paths.append((tmp.name, ext, file.filename))
    
    if not file_paths:
        raise HTTPException(status_code=400, detail="No valid files uploaded")
    
    try:
        vectorstore, doc_info, chunk_count = await process_documents_to_vectorstore(file_paths, session_id)
        
        with SESSION_LOCK:
            session.vectorstore = vectorstore
            session.documents.extend(doc_info)
        
        return {
            "message": f"Successfully processed {len(doc_info)} documents",
            "documents": doc_info,
            "chunks_created": chunk_count,
            "session_id": session_id
        }
    except Exception as e:
        logging.error(f"[Upload] Error processing documents: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing documents: {str(e)}")

@app.post("/api/v1/documents/url")
async def add_document_url(request: QARequest):
    """Add documents via URL (legacy endpoint)."""
    session_id = str(uuid.uuid4())
    session = Session(
        session_id=session_id,
        created_at=datetime.now().isoformat()
    )
    
    with SESSION_LOCK:
        SESSIONS[session_id] = session
    
    file_path, ext = download_file(request.documents)
    
    try:
        vectorstore, doc_info, chunk_count = await process_documents_to_vectorstore(
            [(file_path, ext, "downloaded_document")], session_id
        )
        
        with SESSION_LOCK:
            session.vectorstore = vectorstore
            session.documents.extend(doc_info)
        
        # Process questions if any
        if request.questions:
            retriever = vectorstore.as_retriever()
            answers = []
            
            for question in request.questions:
                retrieved_docs = await retriever.ainvoke(question)
                context_str = "\n\n".join([f"Content: {doc.page_content}" for doc in retrieved_docs])
                
                prompt = f"""CONTEXT:
{context_str}

QUESTION: {question}"""
                
                answer = await generate_text_with_provider(
                    prompt=prompt,
                    system_prompt=ml_models["qa_system_prompt"],
                    temperature=0.2,
                    max_tokens=1024
                )
                answers.append(answer)
            
            return {"session_id": session_id, "answers": answers}
        
        return {"session_id": session_id, "message": "Document uploaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/chat")
async def chat(request: ChatRequest):
    """Chat with documents in a session."""
    with SESSION_LOCK:
        if request.session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        session = SESSIONS[request.session_id]
    
    if not session.vectorstore:
        raise HTTPException(status_code=400, detail="No documents uploaded for this session")
    
    # Retrieve relevant documents
    retriever = session.vectorstore.as_retriever(search_kwargs={"k": 5})
    retrieved_docs = await retriever.ainvoke(request.message)
    
    sources = []
    for doc in retrieved_docs:
        sources.append({
            "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            "metadata": doc.metadata
        })
    
    # Build context from chat history (last 5 messages)
    history_context = ""
    recent_history = session.chat_history[-5:] if len(session.chat_history) > 5 else session.chat_history
    for msg in recent_history:
        history_context += f"{msg.role.upper()}: {msg.content}\n"
    
    context_str = "\n\n".join([f"Source: {doc.metadata.get('source', 'N/A')}\nContent: {doc.page_content}" for doc in retrieved_docs])
    
    prompt = f"""CONVERSATION HISTORY:
{history_context}

DOCUMENT CONTEXT:
{context_str}

USER QUESTION: {request.message}

Provide a helpful, accurate response based on the document context."""
    
    # Use provider abstraction
    answer = await generate_text_with_provider(
        prompt=prompt,
        system_prompt=ml_models["qa_system_prompt"],
        temperature=0.2,
        max_tokens=1024
    )
    
    # Save to chat history
    with SESSION_LOCK:
        session.chat_history.append(ChatMessage(role="user", content=request.message))
        session.chat_history.append(ChatMessage(role="assistant", content=answer, sources=sources))
    
    return ChatResponse(response=answer, sources=sources)

@app.get("/api/v1/sessions/{session_id}/history")
async def get_chat_history(session_id: str):
    """Get chat history for a session."""
    with SESSION_LOCK:
        if session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        session = SESSIONS[session_id]
    
    history = [
        {
            "role": msg.role,
            "content": msg.content,
            "timestamp": msg.timestamp,
            "sources": msg.sources
        }
        for msg in session.chat_history
    ]
    
    return {"session_id": session_id, "history": history}

@app.post("/api/v1/documents/summarize")
async def summarize(request: SummaryRequest):
    """Generate a summary of documents in a session."""
    with SESSION_LOCK:
        if request.session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        session = SESSIONS[request.session_id]
    
    if not session.vectorstore:
        raise HTTPException(status_code=400, detail="No documents uploaded for this session")
    
    try:
        summary = await generate_summary(session.vectorstore, request.focus_areas)
        
        with SESSION_LOCK:
            session.document_summary = summary
        
        return {"summary": summary, "session_id": request.session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating summary: {str(e)}")

@app.post("/api/v1/documents/analyze")
async def analyze(request: AnalysisRequest):
    """Analyze documents in a session."""
    with SESSION_LOCK:
        if request.session_id not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        session = SESSIONS[request.session_id]
    
    if not session.vectorstore:
        raise HTTPException(status_code=400, detail="No documents uploaded for this session")
    
    try:
        analysis = await generate_analysis(session.vectorstore, request.analysis_type)
        return {"analysis": analysis, "type": request.analysis_type, "session_id": request.session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating analysis: {str(e)}")

@app.post("/hackrx/run", response_model=QAResponse)
async def hackrx_run(request: QARequest):
    """Legacy endpoint for backward compatibility."""
    logging.info("[hackrx_run] Legacy endpoint called")
    
    session_id = str(uuid.uuid4())
    session = Session(
        session_id=session_id,
        created_at=datetime.now().isoformat()
    )
    
    with SESSION_LOCK:
        SESSIONS[session_id] = session
    
    try:
        file_path, ext = download_file(request.documents)
        vectorstore, doc_info, chunk_count = await process_documents_to_vectorstore(
            [(file_path, ext, "document")], session_id
        )
        
        with SESSION_LOCK:
            session.vectorstore = vectorstore
        
        retriever = vectorstore.as_retriever()
        answers = []
        
        for question in request.questions:
            retrieved_docs = await retriever.ainvoke(question)
            context_str = "\n\n".join([f"Content: {doc.page_content}" for doc in retrieved_docs])
            
            prompt = f"""CONTEXT:
{context_str}

QUESTION: {question}"""
            
            answer = await generate_text_with_provider(
                prompt=prompt,
                system_prompt=ml_models["qa_system_prompt"],
                temperature=0.2,
                max_tokens=1024
            )
            answers.append(answer)
        
        return QAResponse(answers=answers)
    except Exception as e:
        logging.error(f"[hackrx_run] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
