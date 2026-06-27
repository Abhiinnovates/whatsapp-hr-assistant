"""
Document Retrieval Module
Handles querying the vector store and retrieving relevant documents
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List, Dict, Any, Optional, Tuple
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """Handles document retrieval from the vector store"""

    def __init__(
        self,
        vector_store_path: str = "vectorstore",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 3,
    ):
        self.vector_store_path = vector_store_path
        self.top_k = top_k
        self.vectorstore = None

        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Try to load existing vector store
        self.load_vectorstore()

    def load_vectorstore(self) -> bool:
        """Load vector store from disk"""
        if not os.path.exists(self.vector_store_path):
            logger.warning(f"Vector store not found at {self.vector_store_path}")
            return False

        try:
            self.vectorstore = FAISS.load_local(
                self.vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info(f"Vector store loaded from {self.vector_store_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return False

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for a query"""
        if self.vectorstore is None:
            logger.error("No vector store loaded!")
            return []

        if top_k is None:
            top_k = self.top_k

        try:
            # Retrieve documents with scores
            if score_threshold is not None:
                # Using similarity search with score threshold
                docs_with_scores = (
                    self.vectorstore.similarity_search_with_relevance_scores(
                        query, k=top_k, score_threshold=score_threshold
                    )
                )
                results = []
                for doc, score in docs_with_scores:
                    results.append(
                        {
                            "content": doc.page_content,
                            "metadata": doc.metadata,
                            "relevance_score": score,
                        }
                    )
            else:
                # Simple similarity search
                docs = self.vectorstore.similarity_search(query, k=top_k)
                results = []
                for doc in docs:
                    results.append(
                        {
                            "content": doc.page_content,
                            "metadata": doc.metadata,
                            "relevance_score": None,
                        }
                    )

            logger.info(
                f"Retrieved {len(results)} documents for query: {query[:50]}..."
            )
            return results

        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []

    def retrieve_with_context(
        self, query: str, top_k: Optional[int] = None, include_scores: bool = True
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Retrieve documents and format them as context"""
        results = self.retrieve(query, top_k)

        if not results:
            return "No relevant documents found.", []

        # Format context
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[Document {i}]")
            context_parts.append(result["content"])
            context_parts.append("---")

        context = "\n".join(context_parts)
        return context, results

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the retriever"""
        stats = {
            "vector_store_path": self.vector_store_path,
            "top_k": self.top_k,
            "vectorstore_loaded": self.vectorstore is not None,
        }

        if self.vectorstore:
            try:
                stats["index_size"] = self.vectorstore.index.ntotal
            except:
                stats["index_size"] = "Unknown"

        return stats


def main():
    """Test the retriever"""
    import sys

    # Set up logging
    logging.basicConfig(level=logging.INFO)

    # Test queries
    test_queries = [
        "What is the company policy on leave?",
        "Tell me about remote work policy",
        "How many vacation days do employees get?",
        "What is the sick leave policy?",
    ]

    # Initialize retriever
    retriever = DocumentRetriever(top_k=3)

    if not retriever.vectorstore:
        print("❌ No vector store found! Run ingest.py first.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("🔍 Testing Document Retriever")
    print("=" * 60)

    for query in test_queries:
        print(f"\n📝 Query: {query}")
        print("-" * 40)

        context, results = retriever.retrieve_with_context(query)

        if results:
            print(f"✅ Found {len(results)} relevant documents:")
            for i, result in enumerate(results, 1):
                print(f"\n  [{i}] Score: {result.get('relevance_score', 'N/A')}")
                print(f"      Source: {result['metadata'].get('source', 'Unknown')}")
                print(f"      Preview: {result['content'][:150]}...")
        else:
            print("❌ No documents found")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
