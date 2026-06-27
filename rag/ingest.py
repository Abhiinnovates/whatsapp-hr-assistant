"""
Document Ingestion Module
Handles loading, chunking, and preparing documents for the RAG pipeline
"""

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
from tqdm import tqdm
import pickle
import hashlib
from datetime import datetime

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Supported file types
SUPPORTED_LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".csv": CSVLoader,
    ".md": UnstructuredMarkdownLoader,
    ".docx": UnstructuredWordDocumentLoader,
    ".doc": UnstructuredWordDocumentLoader,
}


class DocumentIngestor:
    """Handles document loading, chunking, and vector store creation"""

    def __init__(
        self,
        data_path: str = "data",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        embedding_model: str = "all-MiniLM-L6-v2",
        vector_store_path: str = "vectorstore",
    ):
        self.data_path = data_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.vector_store_path = vector_store_path
        self.documents = []
        self.chunks = []
        self.vectorstore = None

        # Create directories if they don't exist
        os.makedirs(data_path, exist_ok=True)
        os.makedirs(vector_store_path, exist_ok=True)

        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def load_documents(self, recursive: bool = True) -> List:
        """Load all documents from the data directory"""
        logger.info(f"Loading documents from {self.data_path}...")

        if not os.path.exists(self.data_path):
            logger.error(f"Data path '{self.data_path}' does not exist!")
            return []

        documents = []

        if recursive:
            # Walk through all subdirectories
            for root, _, files in os.walk(self.data_path):
                for file in tqdm(files, desc="Loading files"):
                    file_path = os.path.join(root, file)
                    docs = self._load_single_document(file_path)
                    if docs:
                        documents.extend(docs)
        else:
            # Only look in the specified directory
            files = [
                f
                for f in os.listdir(self.data_path)
                if os.path.isfile(os.path.join(self.data_path, f))
            ]
            for file in tqdm(files, desc="Loading files"):
                file_path = os.path.join(self.data_path, file)
                docs = self._load_single_document(file_path)
                if docs:
                    documents.extend(docs)

        self.documents = documents
        logger.info(f"Loaded {len(documents)} documents")
        return documents

    def _load_single_document(self, file_path: str) -> Optional[List]:
        """Load a single document based on its file extension"""
        try:
            file_extension = os.path.splitext(file_path)[1].lower()

            if file_extension not in SUPPORTED_LOADERS:
                logger.warning(f"Skipping unsupported file: {file_path}")
                return None

            loader_class = SUPPORTED_LOADERS[file_extension]

            # Special handling for different loaders
            if file_extension in [".txt", ".csv"]:
                loader = loader_class(file_path, encoding="utf-8")
            else:
                loader = loader_class(file_path)

            docs = loader.load()

            # Add metadata
            for doc in docs:
                doc.metadata.update(
                    {
                        "source": file_path,
                        "file_name": os.path.basename(file_path),
                        "file_type": file_extension[1:],
                        "file_size": os.path.getsize(file_path),
                        "load_timestamp": datetime.now().isoformat(),
                    }
                )

            logger.info(f"Loaded {len(docs)} pages from {os.path.basename(file_path)}")
            return docs

        except Exception as e:
            logger.error(f"Error loading {file_path}: {str(e)}")
            return None

    def chunk_documents(self, documents: Optional[List] = None) -> List:
        """Split documents into chunks"""
        if documents is None:
            documents = self.documents

        if not documents:
            logger.warning("No documents to chunk!")
            return []

        logger.info(f"Chunking {len(documents)} documents...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",  # Paragraph breaks
                "\n",  # Line breaks
                ". ",  # Sentences
                ", ",  # Clauses
                " ",  # Words
                "",  # Characters
            ],
            length_function=len,
            add_start_index=True,
        )

        try:
            chunks = splitter.split_documents(documents)
            self.chunks = chunks
            logger.info(f"Created {len(chunks)} chunks")

            # Add chunk metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = i
                chunk.metadata["chunk_size"] = len(chunk.page_content)

            return chunks
        except Exception as e:
            logger.error(f"Error chunking documents: {str(e)}")
            return []

    def create_vectorstore(self, chunks: Optional[List] = None) -> FAISS:
        """Create a vector store from chunks"""
        if chunks is None:
            chunks = self.chunks

        if not chunks:
            logger.warning("No chunks to create vector store!")
            return None

        logger.info(f"Creating vector store with {len(chunks)} chunks...")

        try:
            vectorstore = FAISS.from_documents(chunks, self.embeddings)
            self.vectorstore = vectorstore
            logger.info("Vector store created successfully!")
            return vectorstore
        except Exception as e:
            logger.error(f"Error creating vector store: {str(e)}")
            return None

    def save_vectorstore(self, path: Optional[str] = None) -> bool:
        """Save vector store to disk"""
        if path is None:
            path = self.vector_store_path

        if self.vectorstore is None:
            logger.warning("No vector store to save!")
            return False

        try:
            self.vectorstore.save_local(path)
            logger.info(f"Vector store saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Error saving vector store: {str(e)}")
            return False

    def load_vectorstore(self, path: Optional[str] = None) -> FAISS:
        """Load vector store from disk"""
        if path is None:
            path = self.vector_store_path

        try:
            vectorstore = FAISS.load_local(path, self.embeddings)
            self.vectorstore = vectorstore
            logger.info(f"Vector store loaded from {path}")
            return vectorstore
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return None

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the processed documents"""
        stats = {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
        }

        if self.chunks:
            chunk_lengths = [len(chunk.page_content) for chunk in self.chunks]
            stats.update(
                {
                    "avg_chunk_size": sum(chunk_lengths) / len(chunk_lengths),
                    "min_chunk_size": min(chunk_lengths),
                    "max_chunk_size": max(chunk_lengths),
                    "total_characters": sum(chunk_lengths),
                }
            )

        # File type distribution
        file_types = {}
        for doc in self.documents:
            file_type = doc.metadata.get("file_type", "unknown")
            file_types[file_type] = file_types.get(file_type, 0) + 1
        stats["file_types"] = file_types

        return stats

    def run_pipeline(self) -> bool:
        """Run the complete ingestion pipeline"""
        try:
            print("\n" + "=" * 60)
            print("🚀 Starting Document Ingestion Pipeline")
            print("=" * 60)

            # Step 1: Load documents
            print(f"\n📁 Step 1: Loading documents from '{self.data_path}'...")
            documents = self.load_documents()

            if not documents:
                print(
                    f"\n❌ No documents found! Please add files to the '{self.data_path}' folder."
                )
                print(f"   Supported formats: PDF, TXT, CSV, MD, DOCX, DOC\n")
                return False

            # Step 2: Chunk documents
            print(f"\n✂️  Step 2: Chunking {len(documents)} documents...")
            chunks = self.chunk_documents(documents)

            if not chunks:
                print("❌ Failed to create chunks!")
                return False

            # Step 3: Create vector store
            print(f"\n🧮 Step 3: Creating vector store with {len(chunks)} chunks...")
            vectorstore = self.create_vectorstore(chunks)

            if vectorstore is None:
                print("❌ Failed to create vector store!")
                return False

            # Step 4: Save vector store
            print(f"\n💾 Step 4: Saving vector store to '{self.vector_store_path}'...")
            if not self.save_vectorstore():
                print("❌ Failed to save vector store!")
                return False

            # Step 5: Display statistics
            stats = self.get_stats()
            print("\n" + "=" * 60)
            print("📊 Pipeline Statistics")
            print("=" * 60)
            print(f"   Documents processed: {stats['total_documents']}")
            print(f"   Chunks created: {stats['total_chunks']}")
            print(f"   Average chunk size: {stats['avg_chunk_size']:.0f} characters")
            print(f"   Total characters: {stats['total_characters']:,}")
            print(f"   File types: {stats.get('file_types', {})}")
            print("=" * 60)

            # Show sample
            if chunks:
                print("\n📄 Sample Chunk:")
                print("-" * 60)
                sample = chunks[0].page_content[:300]
                print(sample)
                if len(chunks[0].page_content) > 300:
                    print("... (truncated)")
                print("-" * 60)
                print(f"📋 Metadata: {chunks[0].metadata}")

            print(f"\n✅ Pipeline completed successfully!")
            print(f"   Vector store saved to: {self.vector_store_path}")
            print("=" * 60 + "\n")

            return True

        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            return False


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Document Ingestion Pipeline")
    parser.add_argument("--data_path", default="data", help="Path to data directory")
    parser.add_argument("--chunk_size", type=int, default=500, help="Chunk size")
    parser.add_argument("--chunk_overlap", type=int, default=100, help="Chunk overlap")
    parser.add_argument(
        "--embedding_model", default="all-MiniLM-L6-v2", help="Embedding model"
    )
    parser.add_argument(
        "--vector_store_path", default="vectorstore", help="Vector store path"
    )

    args = parser.parse_args()

    # Create ingestor
    ingestor = DocumentIngestor(
        data_path=args.data_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
        vector_store_path=args.vector_store_path,
    )

    # Run pipeline
    ingestor.run_pipeline()


if __name__ == "__main__":
    main()
