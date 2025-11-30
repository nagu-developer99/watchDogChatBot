import os
import logging
from pathlib import Path
from typing import List
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import hashlib

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Processes documents and creates embeddings."""
    
    def __init__(self, device="cuda", chunk_size=1000, chunk_overlap=200, vector_store_path="./data/vector_store"):
        """
        Initialize the document processor.
        
        Args:
            device: Device to use for embeddings (cuda or cpu)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            vector_store_path: Path to store vector database
        """
        self.device = device
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_store_path = vector_store_path
        
        # Initialize embedding model
        logger.info(f"Loading embedding model on {device}...")
        self.embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        # Initialize ChromaDB
        Path(vector_store_path).mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=vector_store_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="log_documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info("Document processor initialized")
        
    def _get_file_hash(self, file_path: str) -> str:
        """Generate a hash for the file to track if it's already processed."""
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def process_file(self, file_path: str):
        """
        Process a file: load, chunk, embed, and store.
        
        Args:
            file_path: Path to the file to process
        """
        try:
            logger.info(f"Processing file: {file_path}")
            
            # Check if file already processed
            file_hash = self._get_file_hash(file_path)
            existing = self.collection.get(where={"file_hash": file_hash})
            
            if existing and len(existing['ids']) > 0:
                logger.info(f"File already processed: {file_path}")
                return
            
            # Load document using UnstructuredFileLoader
            loader = UnstructuredFileLoader(file_path)
            documents = loader.load()
            
            if not documents:
                logger.warning(f"No content extracted from {file_path}")
                return
            
            # Combine all document content
            full_text = "\n\n".join([doc.page_content for doc in documents])
            
            # Split into chunks
            chunks = self.text_splitter.split_text(full_text)
            logger.info(f"Created {len(chunks)} chunks from {file_path}")
            
            if not chunks:
                logger.warning(f"No chunks created from {file_path}")
                return
            
            # Create embeddings
            embeddings = self.embedding_model.encode(chunks, show_progress_bar=True)
            
            # Prepare metadata
            file_name = Path(file_path).name
            metadatas = [
                {
                    "file_path": file_path,
                    "file_name": file_name,
                    "file_hash": file_hash,
                    "chunk_index": i
                }
                for i in range(len(chunks))
            ]
            
            # Generate IDs
            ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
            
            # Add to ChromaDB
            self.collection.add(
                embeddings=embeddings.tolist(),
                documents=chunks,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Successfully processed and stored {len(chunks)} chunks from {file_path}")
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}", exc_info=True)
    
    def search(self, query: str, n_results: int = 5) -> List[dict]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            n_results: Number of results to return
            
        Returns:
            List of relevant documents with metadata
        """
        try:
            # Create query embedding
            query_embedding = self.embedding_model.encode([query])[0]
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=n_results
            )
            
            # Format results
            formatted_results = []
            if results and results['documents']:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        'content': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else None
                    })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching: {e}", exc_info=True)
            return []
    
    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        try:
            count = self.collection.count()
            return {
                "total_chunks": count,
                "collection_name": self.collection.name
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {"total_chunks": 0, "collection_name": "unknown"}
