# WatchDog ChatBot

A sophisticated Python chatbot application that monitors log files, processes them using advanced NLP techniques, and provides an interactive chat interface to query the content using various LLM providers.

## Features

- **File Monitoring**: Automatically watches for new files in a specified directory using Python's Watchdog library
- **Document Processing**: 
  - Uses UnstructuredLoader for parsing various file formats
  - Creates embeddings with SentenceTransformer (BAAI/bge-large-en-v1.5)
  - Stores vectors in ChromaDB for efficient similarity search
- **Multiple LLM Providers**:
  - OpenAI (GPT-4o, GPT-4-turbo, GPT-3.5-turbo)
  - Google Gemini (Gemini Pro, Gemini 1.5 Flash, Gemini 1.5 Pro)
  - Ollama (local models)
- **Interactive UI**: Streamlit-based chat interface with settings panel
- **Docker Support**: Containerized solution with CUDA support for GPU acceleration
- **Flexible Configuration**: Environment-based configuration for easy deployment

## Architecture

```
watchDogChatBot/
├── app.py                    # Streamlit UI application
├── main.py                   # Application entry point
├── file_watcher.py           # File monitoring service
├── document_processor.py     # Document parsing and embedding
├── llm_providers.py          # LLM provider integrations
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker image definition
├── docker-compose.yml        # Docker Compose configuration
├── .env.example              # Environment variables template
└── README.md                 # This file
```

## Prerequisites

- Docker with NVIDIA GPU support (for CUDA acceleration)
- Docker Compose
- API keys for LLM providers (OpenAI, Google Gemini)
- Ollama installed (optional, for local models)

## Quick Start

### 1. Clone and Setup

```bash
cd /home/pillan/Documents/pyprojs/watchDogChatBot
cp .env.example .env
```

### 2. Configure Environment

Edit `.env` file with your settings:

```env
# Device configuration (cuda or cpu)
DEVICE=cuda

# Log directory to monitor (host path)
LOG_PATH=/var/test/logs

# API Keys
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# Ollama Configuration
OLLAMA_HOST=http://localhost:11434

# Vector Store Configuration
VECTOR_STORE_PATH=./data/vector_store
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Streamlit Configuration
STREAMLIT_SERVER_PORT=8501
```

### 3. Create Log Directory

```bash
sudo mkdir -p /var/test/logs
sudo chmod 755 /var/test/logs
```

### 4. Build and Run

```bash
# Build the Docker image
docker-compose build

# Start the application
docker-compose up
```

The application will be available at `http://localhost:8501`

## Usage

### Adding Log Files

Simply add files to the monitored directory:

```bash
cp your_log_file.txt /var/test/logs/
```

The file watcher will automatically detect and process the new file.

### Chatting

1. Open your browser to `http://localhost:8501`
2. Use the settings sidebar (top right) to:
   - Select your preferred LLM provider (OpenAI, Gemini, or Ollama)
   - Choose the model you want to use
   - View document statistics
3. Type your questions in the text box at the bottom
4. The chatbot will search relevant content from your logs and provide contextual answers

### Settings Panel

- **LLM Provider**: Choose between OpenAI, Gemini, or Ollama
- **Model Selection**: 
  - OpenAI: gpt-4o, gpt-4-turbo, gpt-3.5-turbo
  - Gemini: gemini-pro, gemini-1.5-flash, gemini-1.5-pro
  - Ollama: Auto-populated from available local models (read-only)
- **Document Statistics**: Shows total number of processed chunks
- **Clear Chat**: Reset conversation history

## Docker Configuration

### CPU-Only Mode

If you don't have GPU support, modify `docker-compose.yml`:

1. Remove the `deploy` section
2. Set `DEVICE=cpu` in `.env`

### Custom Ports

Change the port in `.env`:

```env
STREAMLIT_SERVER_PORT=8080
```

### Volume Mounts

The application mounts:
- Log directory: `/var/test/logs` (read-only)
- Data directory: `./data` (for vector store persistence)

## Development

### Running Locally (without Docker)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment:
```bash
cp .env.example .env
# Edit .env with your configuration
```

3. Run the application:
```bash
python main.py
```

### Adding New LLM Providers

1. Create a new provider class in `llm_providers.py` that extends `BaseLLMProvider`
2. Implement the `generate()` method
3. Add provider initialization in `app.py`

## Troubleshooting

### GPU Not Detected

Ensure NVIDIA Docker runtime is installed:
```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### Import Errors

These errors are expected in development and will be resolved when running in the Docker container where all dependencies are installed.

### Ollama Connection Issues

Ensure Ollama is running and accessible:
```bash
curl http://localhost:11434/api/tags
```

### File Not Processing

Check logs:
```bash
docker-compose logs -f
```

Verify file permissions on the log directory.

## Environment Variables Reference

| Variable | Description | Default |
|----------|-------------|---------|
| DEVICE | Computing device (cuda/cpu) | cuda |
| LOG_PATH | Directory to monitor | /var/test/logs |
| OPENAI_API_KEY | OpenAI API key | - |
| GEMINI_API_KEY | Google Gemini API key | - |
| OLLAMA_HOST | Ollama server URL | http://localhost:11434 |
| VECTOR_STORE_PATH | Vector database path | ./data/vector_store |
| CHUNK_SIZE | Text chunk size | 1000 |
| CHUNK_OVERLAP | Chunk overlap size | 200 |
| STREAMLIT_SERVER_PORT | Streamlit port | 8501 |

## Technology Stack

- **Python 3.10**: Core language
- **Streamlit**: Web UI framework
- **Watchdog**: File system monitoring
- **LangChain**: Document loading and processing
- **Unstructured**: Document parsing
- **SentenceTransformers**: Embedding generation
- **ChromaDB**: Vector database
- **OpenAI API**: GPT models
- **Google Generative AI**: Gemini models
- **Ollama**: Local LLM support
- **Docker**: Containerization
- **NVIDIA CUDA**: GPU acceleration

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues and questions, please open an issue on the GitHub repository.
