#!/usr/bin/env python3
"""
Main entry point for the WatchDog ChatBot application.
This script starts the file watcher and Streamlit app.
"""

import os
import sys
import logging
import threading
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from file_watcher import FileWatcher
from document_processor import DocumentProcessor

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('app.log')
    ]
)

logger = logging.getLogger(__name__)


def process_existing_files(watch_path: str, processor: DocumentProcessor):
    """Process any existing files in the watch directory."""
    try:
        path = Path(watch_path)
        if not path.exists():
            logger.info(f"Watch path does not exist yet: {watch_path}")
            return
        
        logger.info(f"Processing existing files in {watch_path}")
        for file_path in path.iterdir():
            if file_path.is_file():
                logger.info(f"Processing existing file: {file_path}")
                processor.process_file(str(file_path))
    except Exception as e:
        logger.error(f"Error processing existing files: {e}")


def start_file_watcher():
    """Start the file watcher in a separate thread."""
    try:
        # Get configuration from environment
        log_path = os.getenv('LOG_PATH', '/var/test/logs')
        device = os.getenv('DEVICE', 'cpu')
        chunk_size = int(os.getenv('CHUNK_SIZE', 1000))
        chunk_overlap = int(os.getenv('CHUNK_OVERLAP', 200))
        vector_store_path = os.getenv('VECTOR_STORE_PATH', './data/vector_store')
        
        logger.info(f"Initializing document processor with device: {device}")
        
        # Initialize document processor
        processor = DocumentProcessor(
            device=device,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_store_path=vector_store_path
        )
        
        # Process existing files
        process_existing_files(log_path, processor)
        
        # Start file watcher
        logger.info(f"Starting file watcher for: {log_path}")
        watcher = FileWatcher(
            watch_path=log_path,
            callback=processor.process_file
        )
        watcher.start()
        
        logger.info("File watcher started successfully")
        
    except Exception as e:
        logger.error(f"Error starting file watcher: {e}", exc_info=True)


def start_streamlit():
    """Start the Streamlit application."""
    try:
        port = os.getenv('STREAMLIT_SERVER_PORT', '8501')
        
        logger.info(f"Starting Streamlit app on port {port}")
        
        # Run Streamlit
        subprocess.run([
            'streamlit', 'run', 'app.py',
            '--server.port', port,
            '--server.address', '0.0.0.0',
            '--server.headless', 'true',
            '--browser.gatherUsageStats', 'false'
        ])
        
    except Exception as e:
        logger.error(f"Error starting Streamlit: {e}", exc_info=True)


def main():
    """Main entry point."""
    logger.info("Starting WatchDog ChatBot application...")
    
    # Start file watcher in a separate thread
    watcher_thread = threading.Thread(target=start_file_watcher, daemon=True)
    watcher_thread.start()
    
    # Give the watcher a moment to initialize
    import time
    time.sleep(2)
    
    # Start Streamlit (blocking)
    start_streamlit()


if __name__ == "__main__":
    main()
