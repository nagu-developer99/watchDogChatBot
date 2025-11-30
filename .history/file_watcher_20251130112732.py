import os
import time
import threading
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class LogFileHandler(FileSystemEventHandler):
    """Handles new file creation events in the monitored directory."""
    
    def __init__(self, callback):
        """
        Initialize the handler.
        
        Args:
            callback: Function to call when a new file is created
        """
        self.callback = callback
        self.processed_files = set()
        
    def on_created(self, event):
        """Called when a file or directory is created."""
        if event.is_directory:
            return
            
        file_path = event.src_path
        
        # Avoid processing the same file multiple times
        if file_path in self.processed_files:
            return
            
        logger.info(f"New file detected: {file_path}")
        self.processed_files.add(file_path)
        
        # Wait a bit to ensure file is fully written
        time.sleep(1)
        
        # Call the callback function to process the file
        try:
            self.callback(file_path)
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")


class FileWatcher:
    """Monitors a directory for new files and processes them."""
    
    def __init__(self, watch_path, callback):
        """
        Initialize the file watcher.
        
        Args:
            watch_path: Directory path to monitor
            callback: Function to call when a new file is created
        """
        self.watch_path = watch_path
        self.callback = callback
        self.observer = None
        self.thread = None
        
    def start(self):
        """Start watching the directory in a separate thread."""
        # Create directory if it doesn't exist
        Path(self.watch_path).mkdir(parents=True, exist_ok=True)
        
        # Set up the observer
        event_handler = LogFileHandler(self.callback)
        self.observer = Observer()
        self.observer.schedule(event_handler, self.watch_path, recursive=False)
        
        # Start observer in a separate thread
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        
        logger.info(f"File watcher started for: {self.watch_path}")
        
    def _run(self):
        """Run the observer."""
        self.observer.start()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.observer.stop()
        self.observer.join()
        
    def stop(self):
        """Stop watching the directory."""
        if self.observer:
            self.observer.stop()
            self.observer.join()
            logger.info("File watcher stopped")
