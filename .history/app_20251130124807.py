import streamlit as st
import os
import logging
from typing import List, Dict
from llm_providers import LLMManager, OpenAIProvider, GeminiProvider, OllamaProvider
from document_processor import DocumentProcessor

logger = logging.getLogger(__name__)


# Page configuration
st.set_page_config(
    page_title="WatchDog ChatBot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'llm_manager' not in st.session_state:
        st.session_state.llm_manager = None
    
    if 'document_processor' not in st.session_state:
        st.session_state.document_processor = None
    
    if 'current_provider' not in st.session_state:
        st.session_state.current_provider = "OpenAI"
    
    if 'current_model' not in st.session_state:
        st.session_state.current_model = {
            "OpenAI": "gpt-4o",
            "Gemini": "gemini-pro",
            "Ollama": "llama2"
        }
    
    if 'ollama_models' not in st.session_state:
        st.session_state.ollama_models = []


def initialize_llm_manager():
    """Initialize the LLM manager with configured providers."""
    if st.session_state.llm_manager is None:
        llm_manager = LLMManager()
        
        # Ollama - Always try to add first (no API key needed)
        ollama_host = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
        try:
            # Get available models
            models = OllamaProvider.get_available_models(ollama_host)
            st.session_state.ollama_models = models
            
            if models:
                model = st.session_state.current_model["Ollama"]
                if model not in models:
                    model = models[0]
                    st.session_state.current_model["Ollama"] = model
                
                provider = OllamaProvider(host=ollama_host, model=model)
                llm_manager.add_provider("Ollama", provider)
                logger.info(f"Ollama provider added with {len(models)} models")
            else:
                logger.warning("Ollama: No models found")
        except Exception as e:
            logger.error(f"Error initializing Ollama: {e}")
        
        # OpenAI
        openai_key = os.getenv('OPENAI_API_KEY', '')
        if openai_key and openai_key != 'your_openai_api_key_here':
            try:
                provider = OpenAIProvider(
                    api_key=openai_key,
                    model=st.session_state.current_model["OpenAI"]
                )
                llm_manager.add_provider("OpenAI", provider)
            except Exception as e:
                logger.error(f"Error initializing OpenAI: {e}")
        
        # Gemini
        gemini_key = os.getenv('GEMINI_API_KEY', '')
        if gemini_key and gemini_key != 'your_gemini_api_key_here':
            try:
                provider = GeminiProvider(
                    api_key=gemini_key,
                    model=st.session_state.current_model["Gemini"]
                )
                llm_manager.add_provider("Gemini", provider)
            except Exception as e:
                logger.error(f"Error initializing Gemini: {e}")
        
        st.session_state.llm_manager = llm_manager


def initialize_document_processor():
    """Initialize the document processor."""
    if st.session_state.document_processor is None:
        device = os.getenv('DEVICE', 'cpu')
        chunk_size = int(os.getenv('CHUNK_SIZE', 1000))
        chunk_overlap = int(os.getenv('CHUNK_OVERLAP', 200))
        vector_store_path = os.getenv('VECTOR_STORE_PATH', './data/vector_store')
        
        st.session_state.document_processor = DocumentProcessor(
            device=device,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_store_path=vector_store_path
        )


def render_settings_sidebar():
    """Render the settings sidebar."""
    with st.sidebar:
        st.title("⚙️ Settings")
        
        st.divider()
        
        # Provider selection
        st.subheader("LLM Provider")
        
        available_providers = st.session_state.llm_manager.get_available_providers() if st.session_state.llm_manager else []
        
        if not available_providers:
            st.info("💡 Configure Ollama or add API keys in .env file to enable LLM providers")
            st.markdown("**Available Providers:**")
            st.markdown("- 🦙 **Ollama** - No API key needed (install Ollama locally)")
            st.markdown("- 🤖 **OpenAI** - Requires OPENAI_API_KEY")
            st.markdown("- ✨ **Gemini** - Requires GEMINI_API_KEY")
            return
        
        provider = st.selectbox(
            "Select Provider",
            options=available_providers,
            index=available_providers.index(st.session_state.current_provider) if st.session_state.current_provider in available_providers else 0,
            key="provider_select"
        )
        
        # Update provider if changed
        if provider != st.session_state.current_provider:
            st.session_state.current_provider = provider
            st.session_state.llm_manager.set_provider(provider)
        
        st.divider()
        
        # Model selection based on provider
        st.subheader("Model Selection")
        
        if provider == "OpenAI":
            models = ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]
            model = st.selectbox(
                "Select Model",
                options=models,
                index=models.index(st.session_state.current_model["OpenAI"]) if st.session_state.current_model["OpenAI"] in models else 0,
                key="openai_model"
            )
            if model != st.session_state.current_model["OpenAI"]:
                st.session_state.current_model["OpenAI"] = model
                # Reinitialize provider with new model
                openai_key = os.getenv('OPENAI_API_KEY', '')
                if openai_key and openai_key != 'your_openai_api_key_here':
                    provider_obj = OpenAIProvider(api_key=openai_key, model=model)
                    st.session_state.llm_manager.providers["OpenAI"] = provider_obj
        
        elif provider == "Gemini":
            models = ["gemini-pro", "gemini-1.5-flash", "gemini-1.5-pro"]
            model = st.selectbox(
                "Select Model",
                options=models,
                index=models.index(st.session_state.current_model["Gemini"]) if st.session_state.current_model["Gemini"] in models else 0,
                key="gemini_model"
            )
            if model != st.session_state.current_model["Gemini"]:
                st.session_state.current_model["Gemini"] = model
                # Reinitialize provider with new model
                gemini_key = os.getenv('GEMINI_API_KEY', '')
                if gemini_key and gemini_key != 'your_gemini_api_key_here':
                    provider_obj = GeminiProvider(api_key=gemini_key, model=model)
                    st.session_state.llm_manager.providers["Gemini"] = provider_obj
        
        elif provider == "Ollama":
            if st.session_state.ollama_models:
                current_model = st.session_state.current_model["Ollama"]
                model_index = st.session_state.ollama_models.index(current_model) if current_model in st.session_state.ollama_models else 0
                
                model = st.selectbox(
                    "Select Model",
                    options=st.session_state.ollama_models,
                    index=model_index,
                    key="ollama_model"
                )
                
                # Update model if changed
                if model != st.session_state.current_model["Ollama"]:
                    st.session_state.current_model["Ollama"] = model
                    ollama_host = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
                    provider_obj = OllamaProvider(host=ollama_host, model=model)
                    st.session_state.llm_manager.providers["Ollama"] = provider_obj
            else:
                st.warning("No Ollama models available. Make sure Ollama is running.")
        
        st.divider()
        
        # Document stats
        st.subheader("📊 Document Statistics")
        if st.session_state.document_processor:
            stats = st.session_state.document_processor.get_stats()
            st.metric("Total Chunks", stats.get('total_chunks', 0))
        
        st.divider()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_chat_interface():
    """Render the main chat interface."""
    st.title("🤖 WatchDog ChatBot")
    st.caption("Ask questions about your log files")
    
    # Chat message container
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    # Chat input at the bottom
    if prompt := st.chat_input("Ask a question about your logs..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Search for relevant context
                context_docs = []
                if st.session_state.document_processor:
                    results = st.session_state.document_processor.search(prompt, n_results=5)
                    context_docs = [result['content'] for result in results]
                
                # Generate response
                if st.session_state.llm_manager:
                    response = st.session_state.llm_manager.generate(prompt, context=context_docs)
                else:
                    response = "Error: No LLM provider configured."
                
                st.markdown(response)
        
        # Add assistant response to chat
        st.session_state.messages.append({"role": "assistant", "content": response})


def main():
    """Main application entry point."""
    # Initialize session state
    initialize_session_state()
    
    # Initialize components
    initialize_llm_manager()
    initialize_document_processor()
    
    # Render UI
    render_settings_sidebar()
    render_chat_interface()


if __name__ == "__main__":
    main()
