"""
DocuMind AI - Professional Document Intelligence Platform
A modern Streamlit frontend for the AI-powered document analysis API.
"""

import streamlit as st
import requests
import json
import logging
from datetime import datetime
from typing import List, Dict, Optional
import uuid

# Page configuration
st.set_page_config(
    page_title="DocuMind AI | Document Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:8000"

# Custom CSS for professional styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        min-height: 100vh;
    }
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
    }
    
    h2, h3 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    
    /* Cards */
    .card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin: 16px 0;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .card:hover {
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(102, 126, 234, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.2);
    }
    
    /* Chat messages */
    .chat-message {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 16px 20px;
        margin: 12px 0;
        backdrop-filter: blur(10px);
    }
    
    .chat-message.user {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
        border-left: 4px solid #667eea;
        margin-left: 20%;
    }
    
    .chat-message.assistant {
        background: rgba(255, 255, 255, 0.08);
        border-left: 4px solid #10b981;
        margin-right: 20%;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
    }
    
    /* File uploader */
    .stFileUploader {
        background: rgba(255, 255, 255, 0.05);
        border: 2px dashed rgba(102, 126, 234, 0.5);
        border-radius: 16px;
        padding: 32px;
    }
    
    /* Text areas and inputs */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
    }
    
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2) !important;
    }
    
    /* Source citations */
    .source-citation {
        background: rgba(16, 185, 129, 0.1);
        border-left: 3px solid #10b981;
        padding: 8px 12px;
        margin: 8px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.85em;
        color: #94a3b8;
    }
    
    /* Status indicators */
    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }
    
    .status-badge.ready {
        background: rgba(16, 185, 129, 0.2);
        color: #10b981;
    }
    
    .status-badge.processing {
        background: rgba(245, 158, 11, 0.2);
        color: #f59e0b;
    }
    
    .status-badge.empty {
        background: rgba(239, 68, 68, 0.2);
        color: #ef4444;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 4px;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8 !important;
        border-radius: 8px !important;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 4px;
    }
    
    /* Welcome screen */
    .welcome-container {
        text-align: center;
        padding: 60px 20px;
    }
    
    .welcome-icon {
        font-size: 80px;
        margin-bottom: 24px;
    }
    
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 24px;
        margin-top: 40px;
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        background: rgba(255, 255, 255, 0.08);
        transform: translateY(-4px);
    }
    
    .feature-icon {
        font-size: 40px;
        margin-bottom: 16px;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
    }
    
    /* Select box */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "documents" not in st.session_state:
    st.session_state.documents = []
if "current_tab" not in st.session_state:
    st.session_state.current_tab = "chat"
if "summary" not in st.session_state:
    st.session_state.summary = None
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "provider_info" not in st.session_state:
    st.session_state.provider_info = None

def get_provider_info():
    """Get current AI provider info from backend."""
    try:
        response = requests.get(f"{API_BASE_URL}/api/v1/provider")
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        logging.error(f"Error fetching provider info: {e}")
    return None

def set_provider(provider: str, model: Optional[str] = None):
    """Set the AI provider and model."""
    try:
        payload = {"provider": provider}
        if model:
            payload["model"] = model
        
        response = requests.post(f"{API_BASE_URL}/api/v1/provider", json=payload)
        if response.status_code == 200:
            st.session_state.provider_info = response.json().get("config")
            return True
        else:
            st.error(f"Failed to switch provider: {response.text}")
    except Exception as e:
        st.error(f"Error switching provider: {e}")
    return False

def create_session():
    """Create a new chat session."""
    try:
        response = requests.post(f"{API_BASE_URL}/api/v1/sessions")
        if response.status_code == 200:
            data = response.json()
            st.session_state.session_id = data["session_id"]
            st.session_state.chat_history = []
            st.session_state.documents = []
            st.session_state.summary = None
            st.session_state.analysis = None
            return True
    except Exception as e:
        st.error(f"Error creating session: {e}")
    return False

def upload_documents(files):
    """Upload documents to the current session."""
    if not st.session_state.session_id:
        if not create_session():
            return None
    
    try:
        files_to_upload = [("files", (f.name, f.getvalue(), f.type)) for f in files]
        data = {"session_id": st.session_state.session_id}
        
        response = requests.post(
            f"{API_BASE_URL}/api/v1/documents/upload",
            files=files_to_upload,
            data=data
        )
        
        if response.status_code == 200:
            result = response.json()
            st.session_state.documents.extend(result.get("documents", []))
            return result
        else:
            st.error(f"Upload failed: {response.text}")
    except Exception as e:
        st.error(f"Error uploading documents: {e}")
    return None

def send_chat_message(message: str):
    """Send a chat message and get response."""
    if not st.session_state.session_id:
        st.error("No active session. Please upload documents first.")
        return None
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/v1/chat",
            json={"session_id": st.session_state.session_id, "message": message}
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Chat error: {response.text}")
    except Exception as e:
        st.error(f"Error sending message: {e}")
    return None

def get_chat_history():
    """Get chat history for current session."""
    if not st.session_state.session_id:
        return []
    
    try:
        response = requests.get(
            f"{API_BASE_URL}/api/v1/sessions/{st.session_state.session_id}/history"
        )
        if response.status_code == 200:
            return response.json().get("history", [])
    except Exception as e:
        st.error(f"Error fetching history: {e}")
    return []

def generate_summary(focus_areas: Optional[List[str]] = None):
    """Generate document summary."""
    if not st.session_state.session_id:
        st.error("No active session. Please upload documents first.")
        return None
    
    try:
        payload = {"session_id": st.session_state.session_id}
        if focus_areas:
            payload["focus_areas"] = focus_areas
        
        response = requests.post(
            f"{API_BASE_URL}/api/v1/documents/summarize",
            json=payload
        )
        
        if response.status_code == 200:
            return response.json().get("summary")
        else:
            st.error(f"Summary error: {response.text}")
    except Exception as e:
        st.error(f"Error generating summary: {e}")
    return None

def generate_analysis(analysis_type: str = "comprehensive"):
    """Generate document analysis."""
    if not st.session_state.session_id:
        st.error("No active session. Please upload documents first.")
        return None
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/v1/documents/analyze",
            json={"session_id": st.session_state.session_id, "analysis_type": analysis_type}
        )
        
        if response.status_code == 200:
            return response.json().get("analysis")
        else:
            st.error(f"Analysis error: {response.text}")
    except Exception as e:
        st.error(f"Error generating analysis: {e}")
    return None

def check_api_health():
    """Check if API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1 style="font-size: 28px; margin: 0;">🧠 DocuMind AI</h1>
        <p style="color: #94a3b8; margin: 8px 0 0 0; font-size: 14px;">Document Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    # API Status
    if check_api_health():
        st.markdown('<span class="status-badge ready">🟢 API Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge empty">🔴 API Disconnected</span>', unsafe_allow_html=True)
        st.warning("Backend API is not running. Start it with: `python app.py`")
    
    st.divider()
    
    # AI Provider Selection
    st.subheader("🤖 AI Provider")
    
    # Fetch provider info on startup
    if st.session_state.provider_info is None:
        st.session_state.provider_info = get_provider_info()
    
    provider_info = st.session_state.provider_info
    
    if provider_info:
        current_provider = provider_info.get("current_provider", "unknown")
        available_providers = provider_info.get("available_providers", [])
        groq_models = provider_info.get("groq_models", {})
        
        # Show current provider badge
        provider_emoji = {"groq": "⚡", "vertex": "🔮"}
        st.markdown(f"""
        <div style="text-align: center; margin: 10px 0;">
            <span class="status-badge ready">{provider_emoji.get(current_provider, "🤖")} {current_provider.upper()}</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Provider selection
        if len(available_providers) > 1:
            new_provider = st.selectbox(
                "Switch Provider",
                available_providers,
                index=available_providers.index(current_provider) if current_provider in available_providers else 0,
                format_func=lambda x: f"⚡ Groq (Fast)" if x == "groq" else f"🔮 Vertex AI (Google)"
            )
            
            # Model selection for Groq
            if new_provider == "groq" and groq_models:
                current_model = provider_info.get("current_groq_model", "llama-3.1-70b-versatile")
                model_options = list(groq_models.values())
                model_names = list(groq_models.keys())
                
                # Find current model index
                current_idx = 0
                if current_model in model_options:
                    current_idx = model_options.index(current_model)
                
                selected_model_name = st.selectbox(
                    "Model",
                    model_names,
                    index=current_idx,
                    format_func=lambda x: f"{x.replace('-', ' ').title()}"
                )
                selected_model = groq_models[selected_model_name]
                
                if st.button("🔄 Switch Provider/Model", use_container_width=True, type="primary"):
                    with st.spinner("Switching..."):
                        if set_provider(new_provider, selected_model):
                            st.success(f"✅ Switched to {new_provider}!")
                            st.rerun()
            else:
                if new_provider != current_provider:
                    if st.button("🔄 Switch Provider", use_container_width=True, type="primary"):
                        with st.spinner("Switching..."):
                            if set_provider(new_provider):
                                st.success(f"✅ Switched to {new_provider}!")
                                st.rerun()
        else:
            st.info("Only one provider available")
    else:
        st.warning("⚠️ Could not fetch provider info")
    
    st.divider()
    
    # Session Management
    st.subheader("📁 Session")
    
    if st.session_state.session_id:
        st.code(st.session_state.session_id[:8] + "...", language=None)
        if st.button("🔄 New Session", use_container_width=True):
            create_session()
            st.rerun()
    else:
        if st.button("➕ Create Session", use_container_width=True):
            create_session()
            st.rerun()
    
    st.divider()
    
    # Document Upload
    st.subheader("📤 Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Drop your files here",
        type=["pdf", "docx", "txt", "eml"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files and st.button("🚀 Process Documents", use_container_width=True, type="primary"):
        with st.spinner("Processing documents..."):
            result = upload_documents(uploaded_files)
            if result:
                st.success(f"✅ Processed {len(result['documents'])} documents!")
                st.session_state.chat_history = []
                st.rerun()
    
    # Document List
    if st.session_state.documents:
        st.divider()
        st.subheader("📄 Documents")
        for doc in st.session_state.documents:
            st.markdown(f"""
            <div class="card" style="padding: 12px; margin: 8px 0;">
                <p style="margin: 0; font-weight: 600;">📄 {doc['filename']}</p>
                <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 12px;">
                    {doc['type']} • {doc['pages']} pages
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    st.divider()
    
    # Navigation
    st.subheader("🧭 Navigation")
    nav_options = ["💬 Chat", "📝 Summary", "🔍 Analysis", "📊 History"]
    selected_nav = st.radio("", nav_options, label_visibility="collapsed")
    st.session_state.current_tab = selected_nav.lower().replace(" ", "_")
    
    st.divider()
    
    # Footer
    st.markdown("""
    <div style="text-align: center; color: #64748b; font-size: 12px; padding: 20px 0;">
        <p>Powered by Groq & Google Vertex AI</p>
        <p>v2.0.0 • Built with Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

# Main Content Area
if st.session_state.current_tab == "💬_chat":
    st.title("💬 Chat with Your Documents")
    
    if not st.session_state.session_id or not st.session_state.documents:
        # Welcome screen
        st.markdown("""
        <div class="welcome-container">
            <div class="welcome-icon">🧠</div>
            <h2>Welcome to DocuMind AI</h2>
            <p style="color: #94a3b8; font-size: 18px; max-width: 600px; margin: 0 auto;">
                Upload your documents and ask questions, get summaries, or analyze content using advanced AI.
            </p>
            
            <div class="feature-grid">
                <div class="feature-card">
                    <div class="feature-icon">💬</div>
                    <h4>Smart Q&A</h4>
                    <p style="color: #94a3b8; font-size: 14px;">Ask questions and get accurate answers from your documents</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">📝</div>
                    <h4>Auto Summarization</h4>
                    <p style="color: #94a3b8; font-size: 14px;">Generate comprehensive summaries instantly</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🔍</div>
                    <h4>Deep Analysis</h4>
                    <p style="color: #94a3b8; font-size: 14px;">Extract entities, themes, and sentiment</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">⚡</div>
                    <h4>Groq Powered</h4>
                    <p style="color: #94a3b8; font-size: 14px;">Lightning-fast inference with Groq LPU</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🤖</div>
                    <h4>Multiple Models</h4>
                    <p style="color: #94a3b8; font-size: 14px;">Llama, Mixtral, Gemma & more</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Chat interface
        col1, col2 = st.columns([1, 3])
        
        with col1:
            st.markdown("""
            <div class="card">
                <h4>💡 Quick Prompts</h4>
            </div>
            """, unsafe_allow_html=True)
            
            quick_prompts = [
                "What are the main points?",
                "Summarize this document",
                "What are the key dates mentioned?",
                "Who are the important people?",
                "What action items are there?"
            ]
            
            for prompt in quick_prompts:
                if st.button(prompt, use_container_width=True, key=f"quick_{prompt}"):
                    st.session_state.pending_message = prompt
                    st.rerun()
        
        with col2:
            # Chat container
            chat_container = st.container()
            
            with chat_container:
                # Display chat history
                for msg in st.session_state.chat_history:
                    role_class = "user" if msg["role"] == "user" else "assistant"
                    icon = "👤" if msg["role"] == "user" else "🤖"
                    
                    st.markdown(f"""
                    <div class="chat-message {role_class}">
                        <div style="display: flex; align-items: start; gap: 12px;">
                            <span style="font-size: 20px;">{icon}</span>
                            <div style="flex: 1;">
                                <p style="margin: 0; color: #e2e8f0; line-height: 1.6;">{msg['content']}</p>
                                {'' if msg['role'] == 'user' else f'<p style="margin: 8px 0 0 0; color: #64748b; font-size: 11px;">{msg.get("timestamp", "")}</p>'}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show sources for assistant messages
                    if msg["role"] == "assistant" and msg.get("sources"):
                        with st.expander("📚 View Sources", expanded=False):
                            for i, source in enumerate(msg["sources"][:3]):
                                st.markdown(f"""
                                <div class="source-citation">
                                    <strong>Source {i+1}:</strong> {source.get('content', 'N/A')[:150]}...
                                </div>
                                """, unsafe_allow_html=True)
            
            # Chat input
            st.divider()
            
            # Check for pending message from quick prompts
            if "pending_message" in st.session_state:
                user_message = st.session_state.pending_message
                del st.session_state.pending_message
                
                # Add user message to history
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": user_message,
                    "timestamp": datetime.now().isoformat()
                })
                
                # Get AI response
                with st.spinner("🤔 Thinking..."):
                    response = send_chat_message(user_message)
                    if response:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response["response"],
                            "sources": response.get("sources", []),
                            "timestamp": datetime.now().isoformat()
                        })
                st.rerun()
            
            # Input field
            user_input = st.text_area("Ask a question...", key="chat_input", height=80, 
                                      placeholder="Type your question here...")
            
            col_send, col_clear = st.columns([1, 6])
            with col_send:
                if st.button("📤 Send", type="primary", use_container_width=True):
                    if user_input.strip():
                        # Add user message
                        st.session_state.chat_history.append({
                            "role": "user",
                            "content": user_input,
                            "timestamp": datetime.now().isoformat()
                        })
                        
                        # Get AI response
                        with st.spinner("🤔 Thinking..."):
                            response = send_chat_message(user_input)
                            if response:
                                st.session_state.chat_history.append({
                                    "role": "assistant",
                                    "content": response["response"],
                                    "sources": response.get("sources", []),
                                    "timestamp": datetime.now().isoformat()
                                })
                        st.rerun()
            
            with col_clear:
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    st.session_state.chat_history = []
                    st.rerun()

elif st.session_state.current_tab == "📝_summary":
    st.title("📝 Document Summary")
    
    if not st.session_state.session_id or not st.session_state.documents:
        st.info("👈 Please upload documents first to generate a summary.")
    else:
        col1, col2 = st.columns([2, 3])
        
        with col1:
            st.markdown("""
            <div class="card">
                <h4>⚙️ Summary Options</h4>
            </div>
            """, unsafe_allow_html=True)
            
            focus_areas = st.multiselect(
                "Focus Areas (Optional)",
                ["Business Strategy", "Financial Data", "Technical Details", 
                 "Legal Information", "Key Dates", "Action Items"]
            )
            
            if st.button("✨ Generate Summary", type="primary", use_container_width=True):
                with st.spinner("🤖 Analyzing documents..."):
                    summary = generate_summary(focus_areas if focus_areas else None)
                    if summary:
                        st.session_state.summary = summary
                        st.rerun()
        
        with col2:
            if st.session_state.summary:
                st.markdown("""
                <div class="card" style="background: rgba(102, 126, 234, 0.1); border-color: rgba(102, 126, 234, 0.3);">
                    <h4>📄 Generated Summary</h4>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(st.session_state.summary)
                
                # Export option
                st.download_button(
                    "📥 Download Summary",
                    st.session_state.summary,
                    file_name=f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            else:
                st.markdown("""
                <div style="text-align: center; padding: 60px 20px; color: #64748b;">
                    <div style="font-size: 60px; margin-bottom: 20px;">📝</div>
                    <h3>No Summary Yet</h3>
                    <p>Click "Generate Summary" to create a comprehensive summary of your documents.</p>
                </div>
                """, unsafe_allow_html=True)

elif st.session_state.current_tab == "🔍_analysis":
    st.title("🔍 Document Analysis")
    
    if not st.session_state.session_id or not st.session_state.documents:
        st.info("👈 Please upload documents first to analyze them.")
    else:
        analysis_types = {
            "comprehensive": "📊 Comprehensive Analysis",
            "entities": "👥 People & Organizations",
            "sentiment": "😊 Sentiment Analysis",
            "themes": "🎯 Key Themes"
        }
        
        col1, col2 = st.columns([2, 3])
        
        with col1:
            st.markdown("""
            <div class="card">
                <h4>🔬 Analysis Type</h4>
            </div>
            """, unsafe_allow_html=True)
            
            selected_analysis = st.selectbox(
                "Choose analysis type",
                list(analysis_types.keys()),
                format_func=lambda x: analysis_types[x]
            )
            
            if st.button("🔍 Run Analysis", type="primary", use_container_width=True):
                with st.spinner("🤖 Analyzing documents..."):
                    analysis = generate_analysis(selected_analysis)
                    if analysis:
                        st.session_state.analysis = analysis
                        st.session_state.analysis_type = selected_analysis
                        st.rerun()
        
        with col2:
            if st.session_state.analysis:
                analysis_icon = {
                    "comprehensive": "📊",
                    "entities": "👥",
                    "sentiment": "😊",
                    "themes": "🎯"
                }.get(st.session_state.get("analysis_type", "comprehensive"), "📊")
                
                st.markdown(f"""
                <div class="card" style="background: rgba(16, 185, 129, 0.1); border-color: rgba(16, 185, 129, 0.3);">
                    <h4>{analysis_icon} Analysis Results</h4>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(st.session_state.analysis)
                
                # Export option
                st.download_button(
                    "📥 Download Analysis",
                    st.session_state.analysis,
                    file_name=f"analysis_{st.session_state.get('analysis_type', 'comprehensive')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            else:
                st.markdown("""
                <div style="text-align: center; padding: 60px 20px; color: #64748b;">
                    <div style="font-size: 60px; margin-bottom: 20px;">🔍</div>
                    <h3>No Analysis Yet</h3>
                    <p>Select an analysis type and click "Run Analysis" to explore your documents.</p>
                </div>
                """, unsafe_allow_html=True)

elif st.session_state.current_tab == "📊_history":
    st.title("📊 Chat History")
    
    if not st.session_state.session_id:
        st.info("👈 Please create a session and start chatting to see history.")
    else:
        history = get_chat_history()
        
        if history:
            # Export all history
            history_text = f"Chat History - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            history_text += f"Session: {st.session_state.session_id}\n"
            history_text += "=" * 50 + "\n\n"
            
            for msg in history:
                timestamp = msg.get("timestamp", "")
                if timestamp:
                    try:
                        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                        timestamp = dt.strftime('%Y-%m-%d %H:%M:%S')
                    except:
                        pass
                
                role = "User" if msg["role"] == "user" else "Assistant"
                history_text += f"[{timestamp}] {role}:\n{msg['content']}\n\n"
            
            st.download_button(
                "📥 Export Full History",
                history_text,
                file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
            st.divider()
            
            # Display history
            for msg in history:
                role_class = "user" if msg["role"] == "user" else "assistant"
                icon = "👤" if msg["role"] == "user" else "🤖"
                timestamp = msg.get("timestamp", "")
                if timestamp:
                    try:
                        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                        timestamp = dt.strftime('%Y-%m-%d %H:%M:%S')
                    except:
                        timestamp = ""
                
                st.markdown(f"""
                <div class="chat-message {role_class}">
                    <div style="display: flex; align-items: start; gap: 12px;">
                        <span style="font-size: 20px;">{icon}</span>
                        <div style="flex: 1;">
                            <p style="margin: 0; color: #64748b; font-size: 11px; margin-bottom: 4px;">{timestamp}</p>
                            <p style="margin: 0; color: #e2e8f0; line-height: 1.6;">{msg['content']}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 60px 20px; color: #64748b;">
                <div style="font-size: 60px; margin-bottom: 20px;">📭</div>
                <h3>No Messages Yet</h3>
                <p>Start chatting with your documents to see the conversation history here.</p>
            </div>
            """, unsafe_allow_html=True)
