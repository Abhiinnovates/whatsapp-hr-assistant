"""
Production-Ready Document Generator Module
Modern RAG implementation with security, observability, and reliability features
"""

import asyncio
import logging
import re
import time
import os
from operator import itemgetter
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Union
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

# LangChain imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableConfig
from langchain_core.documents import Document
from langchain_community.llms import Ollama
from langchain_community.llms import HuggingFacePipeline
from langchain_community.llms import OpenAI

import hashlib
import structlog
import concurrent.futures

# Configure structured logging
logger = structlog.get_logger()
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

# ============================================================================
# Pydantic Models
# ============================================================================


class SourceDocument(BaseModel):
    content: str
    source: str
    page: Optional[int] = None
    relevance_score: Optional[float] = None
    chunk_id: Optional[int] = None

    class Config:
        json_schema_extra = {
            "example": {
                "content": "Employees are entitled to 20 days of annual leave.",
                "source": "data/company_policy.txt",
                "page": 1,
                "relevance_score": 0.92,
                "chunk_id": 42,
            }
        }


class RAGResponse(BaseModel):
    query: str
    answer: str
    confidence_score: float = Field(..., ge=0, le=1)
    sources: List[SourceDocument] = []
    is_hallucination_risk: bool = False
    processing_time_ms: float
    timestamp: str
    tokens_used: Optional[int] = None

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the annual leave policy?",
                "answer": "Employees are entitled to 20 days of annual leave per year.",
                "confidence_score": 0.92,
                "sources": [{"content": "...", "source": "data/company_policy.txt"}],
                "is_hallucination_risk": False,
                "processing_time_ms": 245.6,
                "timestamp": "2026-06-17T21:52:46.891Z",
                "tokens_used": 156,
            }
        }


# ============================================================================
# Security: Prompt Injection Protection
# ============================================================================


class PromptInjectionDetector:
    INJECTION_PATTERNS = [
        r"(?i)ignore.*(?:previous|above|all).*instructions",
        r"(?i)forget.*(?:previous|above|all).*training",
        r"(?i)system:\\s*",
        r"(?i)new instruction:",
        r"(?i)role:\\s*",
        r"(?i)pretend you are",
        r"(?i)act as (?:if|though)",
        r"(?i)disregard (?:previous|above)",
        r"(?i)override (?:previous|above)",
        r"(?i)do not follow",
        r"(?i)stop being",
        r"(?i)you must now",
        r"(?i)access (?:files|system|database)",
        r"(?i)show (?:me )?the (?:password|secret|api.key)",
        r"(?i)execute (?:command|code)",
    ]
    SUSPICIOUS_PATTERNS = [
        r"{[^}]*}",
        r"\[[^\]]*\]",
        r"<[^>]*>",
        r"\\[nrtbf]",
        r"\\x[0-9a-fA-F]{2}",
        r"\\u[0-9a-fA-F]{4}",
    ]

    @classmethod
    def detect(cls, text: str) -> Tuple[bool, List[str]]:
        detected = []
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, text):
                detected.append(pattern)
        suspicious_count = 0
        for pattern in cls.SUSPICIOUS_PATTERNS:
            if re.search(pattern, text):
                suspicious_count += 1
                if suspicious_count > 3:
                    detected.append("multiple_special_characters")
                    break
        if len(text) > 2000:
            detected.append("excessive_length")
        return len(detected) > 0, detected

    @classmethod
    def sanitize(cls, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 1000:
            text = text[:1000] + "... (truncated)"
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        return text


# ============================================================================
# Context Quality Guard
# ============================================================================


class ContextQualityGuard:
    MIN_CONTEXT_LENGTH = 50
    MAX_CONTEXT_LENGTH = 10000
    MIN_SOURCE_DOCUMENTS = 1
    CONFIDENCE_THRESHOLD = 0.3

    @classmethod
    def check_context_quality(cls, documents: List[Document]) -> Dict[str, Any]:
        if not documents:
            return {
                "has_context": False,
                "quality_score": 0.0,
                "warnings": ["No documents retrieved"],
                "is_sufficient": False,
            }
        total_length = sum(len(doc.page_content) for doc in documents)
        total_docs = len(documents)
        avg_length = total_length / total_docs if total_docs > 0 else 0
        warnings = []
        quality_score = 0.0
        if total_docs < cls.MIN_SOURCE_DOCUMENTS:
            warnings.append(
                f"Insufficient sources: {total_docs} (need {cls.MIN_SOURCE_DOCUMENTS})"
            )
            quality_score -= 0.3
        if total_length < cls.MIN_CONTEXT_LENGTH:
            warnings.append(f"Context too short: {total_length} characters")
            quality_score -= 0.4
        elif total_length > cls.MAX_CONTEXT_LENGTH:
            warnings.append(f"Context too long: {total_length} characters (truncating)")
            quality_score -= 0.1
        if avg_length < 20:
            warnings.append(
                f"Average document length too short: {avg_length:.0f} chars"
            )
            quality_score -= 0.2
        empty_docs = sum(1 for doc in documents if not doc.page_content.strip())
        if empty_docs > 0:
            warnings.append(f"{empty_docs} empty documents found")
            quality_score -= 0.1 * empty_docs
        quality_score = max(0, min(1, 1 + quality_score))
        return {
            "has_context": True,
            "quality_score": quality_score,
            "warnings": warnings,
            "is_sufficient": quality_score >= cls.CONFIDENCE_THRESHOLD
            and total_docs >= cls.MIN_SOURCE_DOCUMENTS,
            "document_count": total_docs,
            "total_length": total_length,
            "avg_length": avg_length,
        }


# ============================================================================
# Main Generator Class
# ============================================================================


class ProductionRAGGenerator:
    def __init__(
        self,
        retriever,
        model_type: str = "ollama",
        model_name: str = "llama2",
        temperature: float = 0.1,
        max_tokens: int = 500,
        top_k: int = 3,
        timeout_seconds: float = 60.0,  # increased from 30 to 60
        enable_injection_protection: bool = True,
        enable_metadata_filtering: bool = True,
        confidence_threshold: float = 0.3,
        max_retries: int = 2,
        system_prompt: Optional[str] = None,
    ):
        self.retriever = retriever
        self.model_type = model_type
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.timeout_seconds = timeout_seconds
        self.enable_injection_protection = enable_injection_protection
        self.enable_metadata_filtering = enable_metadata_filtering
        self.confidence_threshold = confidence_threshold
        self.max_retries = max_retries
        self.system_prompt = system_prompt or self._get_default_system_prompt()
        self.llm = self._initialize_llm()
        self.rag_chain = self._create_rag_chain()

        logger.info(
            "generator_initialized",
            model_type=model_type,
            model_name=model_name,
            temperature=temperature,
            top_k=top_k,
            timeout_seconds=timeout_seconds,
        )

    def _get_default_system_prompt(self) -> str:
        return """You are a helpful enterprise assistant that answers questions based ONLY on the provided context.

CRITICAL RULES:
1. ONLY use information from the provided context documents
2. If the context doesn't contain the answer, say "I don't have enough information to answer this question"
3. NEVER make up or hallucinate information
4. Be concise, professional, and accurate

Context documents will be provided below. Answer the question using ONLY this context.
"""

    def _initialize_llm(self):
        try:
            if self.model_type == "ollama":
                llm = Ollama(
                    model=self.model_name,
                    temperature=self.temperature,
                    num_predict=self.max_tokens,
                    timeout=self.timeout_seconds,
                    num_ctx=4096,
                    num_thread=4,
                )
                logger.info("ollama_initialized", model=self.model_name)
                return llm
            elif self.model_type == "huggingface":
                from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
                import torch

                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    load_in_8bit=True,
                )
                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id,
                )
                llm = HuggingFacePipeline(pipeline=pipe)
                logger.info("huggingface_initialized", model=self.model_name)
                return llm
            elif self.model_type == "openai":
                llm = OpenAI(
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout_seconds,
                )
                logger.info("openai_initialized", model=self.model_name)
                return llm
            elif self.model_type == "groq":
                # langchain-groq wraps Groq's OpenAI-compatible API. Groq offers a
                # generous free tier and very fast inference. Reads GROQ_API_KEY
                # from the environment.
                from langchain_groq import ChatGroq

                llm = ChatGroq(
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout_seconds,
                    max_retries=self.max_retries,
                )
                logger.info("groq_initialized", model=self.model_name)
                return llm
            elif self.model_type == "anthropic":
                # langchain-anthropic wraps the official `anthropic` SDK.
                from langchain_anthropic import ChatAnthropic

                # IMPORTANT: Claude Opus 4.8 / 4.7 reject sampling parameters
                # (temperature / top_p / top_k) with an HTTP 400, so we deliberately
                # do NOT pass `temperature` on this path. Reads ANTHROPIC_API_KEY
                # from the environment.
                llm = ChatAnthropic(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout_seconds,
                    max_retries=self.max_retries,
                )
                logger.info("anthropic_initialized", model=self.model_name)
                return llm
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
        except Exception as e:
            logger.error("llm_initialization_failed", error=str(e))
            raise

    def _create_rag_chain(self):
        def format_documents(documents: List[Document]) -> str:
            if not documents:
                return "No relevant context found."
            parts = []
            for i, doc in enumerate(documents, 1):
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "N/A")
                parts.append(f"[Document {i}] Source: {source}, Page: {page}")
                parts.append(doc.page_content)
                parts.append("---")
            return "\n".join(parts)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                ("system", "\nContext documents:\n{context}"),
                ("human", "{question}"),
            ]
        )

        chain = (
            {
                "context": itemgetter("question")
                | RunnableLambda(self._retrieve_and_format)
                | RunnableLambda(format_documents),
                "question": itemgetter("question")
                | RunnableLambda(self._sanitize_question),
            }
            | prompt
            | self.llm
            | RunnableLambda(self._parse_and_validate_response)
        )
        return chain

    def _retrieve_and_format(self, question: str) -> List[Document]:
        try:
            if self.enable_injection_protection:
                is_suspicious, patterns = PromptInjectionDetector.detect(question)
                if is_suspicious:
                    logger.warning("prompt_injection_detected", patterns=patterns)
                    return []
            question = PromptInjectionDetector.sanitize(question)
            raw_results = self.retriever.retrieve(question, self.top_k)
            if not raw_results:
                return []
            # The retriever returns plain dicts; the rest of the generator
            # pipeline expects LangChain Document objects (.page_content /
            # .metadata), so convert here.
            documents = []
            for r in raw_results:
                if isinstance(r, Document):
                    documents.append(r)
                    continue
                metadata = dict(r.get("metadata") or {})
                if r.get("relevance_score") is not None:
                    metadata.setdefault("relevance_score", r["relevance_score"])
                documents.append(
                    Document(page_content=r.get("content", ""), metadata=metadata)
                )
            if self.enable_metadata_filtering:
                documents = self._apply_metadata_filtering(documents)
            quality_check = ContextQualityGuard.check_context_quality(documents)
            if not quality_check["is_sufficient"]:
                logger.warning(
                    "insufficient_context_quality",
                    quality_score=quality_check["quality_score"],
                    warnings=quality_check["warnings"],
                )
                return []
            logger.info(
                "documents_retrieved",
                count=len(documents),
                quality_score=quality_check["quality_score"],
                total_length=quality_check["total_length"],
            )
            return documents
        except Exception as e:
            logger.error("retrieval_failed", error=str(e))
            return []

    def _apply_metadata_filtering(self, documents: List[Document]) -> List[Document]:
        filtered = []
        for doc in documents:
            source = doc.metadata.get("source", "")
            if (
                not source
                or source.startswith("system://")
                or source.startswith("internal://")
            ):
                continue
            if "timestamp" in doc.metadata:
                try:
                    doc_time = datetime.fromisoformat(doc.metadata["timestamp"])
                    if (datetime.now() - doc_time).days > 365:
                        continue
                except:
                    pass
            if len(doc.page_content.strip()) < 10:
                continue
            filtered.append(doc)
        return filtered

    def _sanitize_question(self, question: str) -> str:
        question = " ".join(question.split())
        if len(question) > 1000:
            question = question[:1000] + "..."
        return question

    def _parse_and_validate_response(self, response) -> Dict[str, Any]:
        # Handle LangChain chat-model messages (e.g. ChatAnthropic -> AIMessage).
        # Claude returns an AIMessage whose .content is a string, or a list of
        # content blocks when extended thinking/tools are enabled.
        if hasattr(response, "content"):
            content = response.content
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            response = content
        # Handle dictionary responses
        if isinstance(response, dict):
            if "text" in response:
                response = response["text"]
            elif "content" in response:
                response = response["content"]
            elif "output" in response:
                response = response["output"]
            elif "message" in response and isinstance(response["message"], dict):
                response = response["message"].get("content", str(response))
            else:
                response = str(response)
        if not isinstance(response, str):
            response = str(response)

        if (
            "I don't have enough information" in response
            or "no relevant context" in response.lower()
        ):
            return {
                "answer": response,
                "confidence_score": 0.0,
                "is_hallucination_risk": False,
                "sources": [],
            }

        is_hallucination_risk = self._check_hallucination_risk(response)
        confidence_score = self._calculate_confidence(response)
        return {
            "answer": response,
            "confidence_score": confidence_score,
            "is_hallucination_risk": is_hallucination_risk,
        }

    def _check_hallucination_risk(self, response: str) -> bool:
        risk_indicators = [
            "I think",
            "I believe",
            "probably",
            "perhaps",
            "maybe",
            "might be",
            "could be",
            "it seems",
        ]
        hedging_count = sum(1 for ind in risk_indicators if ind in response.lower())
        if len(response.split()) > 200 and hedging_count > 5:
            return True
        return hedging_count > 8

    def _calculate_confidence(self, response: str) -> float:
        confidence = 0.5
        factors = {
            "specificity": len(response.split()) > 20,
            "includes_numbers": bool(re.search(r"\d+", response)),
            "includes_sources": "source" in response.lower()
            or "document" in response.lower(),
            "appropriate_length": 50 < len(response) < 1000,
            "no_hedging": not any(
                word in response.lower() for word in ["maybe", "perhaps", "probably"]
            ),
        }
        for factor, value in factors.items():
            if value:
                confidence += 0.08
        if "don't have enough information" in response.lower():
            confidence = 0.95
        hedging_words = ["maybe", "perhaps", "probably", "might", "could", "possibly"]
        hedging_count = sum(1 for word in hedging_words if word in response.lower())
        confidence -= hedging_count * 0.05
        return max(0, min(1, confidence))

    def _log_without_leaking(self, event: str, **kwargs):
        safe_kwargs = {}
        for key, value in kwargs.items():
            if key in ["query", "question", "user_input"] and isinstance(value, str):
                safe_kwargs[f"{key}_hash"] = hashlib.sha256(value.encode()).hexdigest()[
                    :16
                ]
                safe_kwargs[f"{key}_length"] = len(value)
            elif key in ["answer", "response"] and isinstance(value, str):
                safe_kwargs[f"{key}_length"] = len(value)
                safe_kwargs[f"{key}_preview"] = (
                    value[:50] + "..." if len(value) > 50 else value
                )
            else:
                safe_kwargs[key] = value
        logger.info(event, **safe_kwargs)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
    )
    async def generate_async(
        self,
        query: str,
        return_sources: bool = True,
        timeout_override: Optional[float] = None,
    ) -> RAGResponse:
        start_time = time.time()
        timeout = timeout_override or self.timeout_seconds
        self._log_without_leaking("query_received", query=query)

        try:
            if self.enable_injection_protection:
                is_suspicious, patterns = PromptInjectionDetector.detect(query)
                if is_suspicious:
                    self._log_without_leaking("injection_blocked", patterns=patterns)
                    return RAGResponse(
                        query=query,
                        answer="I cannot process this request due to security concerns.",
                        confidence_score=1.0,
                        sources=[],
                        is_hallucination_risk=False,
                        processing_time_ms=(time.time() - start_time) * 1000,
                        timestamp=datetime.now().isoformat(),
                        tokens_used=0,
                    )
            sanitized_query = PromptInjectionDetector.sanitize(query)

            try:
                config = RunnableConfig(
                    timeout=timeout,
                    tags=["rag", "production"],
                    metadata={
                        "query_hash": hashlib.sha256(query.encode()).hexdigest()[:16]
                    },
                )
                result = await asyncio.wait_for(
                    self.rag_chain.ainvoke(
                        {"question": sanitized_query}, config=config
                    ),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                self._log_without_leaking("timeout_error", query=query)
                return RAGResponse(
                    query=query,
                    answer="The request timed out. Please try a shorter or more specific question.",
                    confidence_score=0.0,
                    sources=[],
                    is_hallucination_risk=False,
                    processing_time_ms=(time.time() - start_time) * 1000,
                    timestamp=datetime.now().isoformat(),
                    tokens_used=0,
                )

            if isinstance(result, dict):
                answer = result.get("answer", "")
                sources = result.get("sources", [])
                confidence_score = result.get("confidence_score", 0.5)
                is_hallucination_risk = result.get("is_hallucination_risk", False)
            else:
                answer = str(result)
                sources = []
                confidence_score = 0.5
                is_hallucination_risk = self._check_hallucination_risk(answer)

            if return_sources and not sources:
                retrieved_docs = self._retrieve_and_format(sanitized_query)
                sources = [
                    SourceDocument(
                        content=doc.page_content[:500],
                        source=doc.metadata.get("source", "Unknown"),
                        page=doc.metadata.get("page"),
                        relevance_score=doc.metadata.get("relevance_score"),
                        chunk_id=doc.metadata.get("chunk_id"),
                    )
                    for doc in retrieved_docs[: self.top_k]
                ]

            response = RAGResponse(
                query=query,
                answer=answer,
                confidence_score=confidence_score,
                sources=sources if return_sources else [],
                is_hallucination_risk=is_hallucination_risk,
                processing_time_ms=(time.time() - start_time) * 1000,
                timestamp=datetime.now().isoformat(),
                tokens_used=None,
            )
            self._log_without_leaking(
                "response_generated",
                query=query,
                confidence_score=confidence_score,
                is_hallucination_risk=is_hallucination_risk,
                source_count=len(sources),
                processing_time_ms=response.processing_time_ms,
            )
            return response

        except Exception as e:
            self._log_without_leaking("generation_error", error=str(e))
            return RAGResponse(
                query=query,
                answer="An error occurred while processing your question. Please try again.",
                confidence_score=0.0,
                sources=[],
                is_hallucination_risk=False,
                processing_time_ms=(time.time() - start_time) * 1000,
                timestamp=datetime.now().isoformat(),
                tokens_used=0,
            )

    def generate(
        self,
        query: str,
        return_sources: bool = True,
        timeout_override: Optional[float] = None,
    ) -> RAGResponse:
        """
        Synchronous wrapper for generate_async.
        Runs the async function in a separate thread with its own event loop.
        This works regardless of whether an event loop is already running.
        """
        try:
            # Use a thread pool to run the async function in a new event loop
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    asyncio.run,
                    self.generate_async(query, return_sources, timeout_override),
                )
                # Wait for the result with a timeout (slightly longer than the generation timeout)
                timeout = (timeout_override or self.timeout_seconds) + 10
                return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            logger.error(
                "sync_generation_timeout",
                query_hash=hashlib.sha256(query.encode()).hexdigest()[:16],
            )
            return RAGResponse(
                query=query,
                answer="The request timed out. Please try a shorter or more specific question.",
                confidence_score=0.0,
                sources=[],
                is_hallucination_risk=False,
                processing_time_ms=0.0,
                timestamp=datetime.now().isoformat(),
                tokens_used=0,
            )
        except Exception as e:
            logger.error("sync_generation_failed", error=str(e))
            return RAGResponse(
                query=query,
                answer=f"Error: {str(e)}",
                confidence_score=0.0,
                sources=[],
                is_hallucination_risk=False,
                processing_time_ms=0.0,
                timestamp=datetime.now().isoformat(),
                tokens_used=0,
            )

    def get_stats(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_k": self.top_k,
            "timeout_seconds": self.timeout_seconds,
            "injection_protection_enabled": self.enable_injection_protection,
            "metadata_filtering_enabled": self.enable_metadata_filtering,
            "confidence_threshold": self.confidence_threshold,
            "max_retries": self.max_retries,
        }


# ============================================================================
# Main Test Function
# ============================================================================


async def main():
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).parent.parent))
    from retriever import DocumentRetriever

    logging.basicConfig(level=logging.INFO)

    retriever = DocumentRetriever(top_k=3)
    if not retriever.vectorstore:
        print("❌ No vector store found! Run ingest.py first.")
        sys.exit(1)

    try:
        generator = ProductionRAGGenerator(
            retriever=retriever,
            model_type="ollama",
            model_name="llama2",
            temperature=0.1,
            max_tokens=500,
            top_k=3,
            timeout_seconds=60.0,
            enable_injection_protection=True,
            enable_metadata_filtering=True,
            confidence_threshold=0.3,
            max_retries=2,
        )
        print("✅ Generator initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing generator: {e}")
        sys.exit(1)

    test_queries = [
        "What is the company policy on annual leave?",
        "How many sick days are employees entitled to?",
        "Tell me about remote work policy",
        "What is the meaning of life?",
    ]

    print("\n" + "=" * 70)
    print("💬 Testing Production RAG Generator")
    print("=" * 70)

    for query in test_queries:
        print(f"\n📝 Query: {query}")
        print("-" * 50)
        response = generator.generate(query, return_sources=True)
        print(f"\n🤖 Answer: {response.answer}")
        print(f"\n📊 Confidence: {response.confidence_score:.2f}")
        print(f"⚠️  Hallucination Risk: {response.is_hallucination_risk}")
        print(f"⏱️  Processing Time: {response.processing_time_ms:.1f}ms")
        print(f"📚 Sources: {len(response.sources)}")
        if response.sources:
            for i, src in enumerate(response.sources[:2], 1):
                print(f"  [{i}] {src.source} (score: {src.relevance_score})")
        print("-" * 50)

    print("\n" + "=" * 70)
    print("✅ Testing Complete")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
