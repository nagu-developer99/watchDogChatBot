import os
import logging
from typing import List, Dict, Optional
import openai
import google.generativeai as genai
import requests

logger = logging.getLogger(__name__)


class BaseLLMProvider:
    """Base class for LLM providers."""
    
    def generate(self, prompt: str, context: List[str] = None) -> str:
        """Generate a response based on the prompt and context."""
        raise NotImplementedError


class OpenAIProvider(BaseLLMProvider):
    """OpenAI provider for GPT models."""
    
    def __init__(self, api_key: str, model: str = "gpt-4o"):
        """
        Initialize OpenAI provider.
        
        Args:
            api_key: OpenAI API key
            model: Model name (e.g., gpt-4o, gpt-4-turbo)
        """
        self.api_key = api_key
        self.model = model
        openai.api_key = api_key
        logger.info(f"OpenAI provider initialized with model: {model}")
    
    def generate(self, prompt: str, context: List[str] = None) -> str:
        """Generate response using OpenAI."""
        try:
            messages = []
            
            if context:
                context_text = "\n\n".join(context)
                messages.append({
                    "role": "system",
                    "content": f"You are a helpful assistant. Use the following context to answer questions:\n\n{context_text}"
                })
            else:
                messages.append({
                    "role": "system",
                    "content": "You are a helpful assistant."
                })
            
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            response = openai.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating response from OpenAI: {e}")
            return f"Error: {str(e)}"


class GeminiProvider(BaseLLMProvider):
    """Google Gemini provider."""
    
    def __init__(self, api_key: str, model: str = "gemini-pro"):
        """
        Initialize Gemini provider.
        
        Args:
            api_key: Google API key
            model: Model name (e.g., gemini-pro, gemini-1.5-flash)
        """
        self.api_key = api_key
        self.model = model
        genai.configure(api_key=api_key)
        self.client = genai.GenerativeModel(model)
        logger.info(f"Gemini provider initialized with model: {model}")
    
    def generate(self, prompt: str, context: List[str] = None) -> str:
        """Generate response using Gemini."""
        try:
            if context:
                context_text = "\n\n".join(context)
                full_prompt = f"Context:\n{context_text}\n\nQuestion: {prompt}\n\nPlease answer based on the context provided."
            else:
                full_prompt = prompt
            
            response = self.client.generate_content(full_prompt)
            return response.text
            
        except Exception as e:
            logger.error(f"Error generating response from Gemini: {e}")
            return f"Error: {str(e)}"


class OllamaProvider(BaseLLMProvider):
    """Ollama provider for local models."""
    
    def __init__(self, host: str = "http://localhost:11434", model: str = "llama2"):
        """
        Initialize Ollama provider.
        
        Args:
            host: Ollama server URL
            model: Model name
        """
        self.host = host
        self.model = model
        logger.info(f"Ollama provider initialized with model: {model}")
    
    @staticmethod
    def get_available_models(host: str = "http://localhost:11434") -> List[str]:
        """Get list of available Ollama models."""
        try:
            response = requests.get(f"{host}/api/tags")
            if response.status_code == 200:
                models_data = response.json()
                return [model['name'] for model in models_data.get('models', [])]
            return []
        except Exception as e:
            logger.error(f"Error fetching Ollama models: {e}")
            return []
    
    def generate(self, prompt: str, context: List[str] = None) -> str:
        """Generate response using Ollama."""
        try:
            if context:
                context_text = "\n\n".join(context)
                full_prompt = f"Context:\n{context_text}\n\nQuestion: {prompt}\n\nPlease answer based on the context provided."
            else:
                full_prompt = prompt
            
            response = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": full_prompt,
                    "stream": False
                }
            )
            
            if response.status_code == 200:
                return response.json()['response']
            else:
                return f"Error: Ollama returned status code {response.status_code}"
                
        except Exception as e:
            logger.error(f"Error generating response from Ollama: {e}")
            return f"Error: {str(e)}"


class LLMManager:
    """Manages different LLM providers."""
    
    def __init__(self):
        """Initialize the LLM manager."""
        self.providers = {}
        self.current_provider = None
        
    def add_provider(self, name: str, provider: BaseLLMProvider):
        """Add a provider to the manager."""
        self.providers[name] = provider
        if not self.current_provider:
            self.current_provider = name
        logger.info(f"Added provider: {name}")
    
    def set_provider(self, name: str):
        """Set the current provider."""
        if name in self.providers:
            self.current_provider = name
            logger.info(f"Set current provider to: {name}")
        else:
            logger.warning(f"Provider {name} not found")
    
    def generate(self, prompt: str, context: List[str] = None) -> str:
        """Generate response using the current provider."""
        if not self.current_provider or self.current_provider not in self.providers:
            return "Error: No provider configured"
        
        provider = self.providers[self.current_provider]
        return provider.generate(prompt, context)
    
    def get_available_providers(self) -> List[str]:
        """Get list of available providers."""
        return list(self.providers.keys())
