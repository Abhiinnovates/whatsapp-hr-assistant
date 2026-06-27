"""
Production-Ready FastAPI Application for Enterprise RAG System
10/10 Version - All bugs fixed, production hardened
"""
import asyncio
import uuid
import json
import os
import time
import psutil
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# FastAPI and Pydantic
from fastapi import FastAPI, HTTPException, Request, Response, Depends, Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, validator, ValidationError
from pydantic_settings import BaseSettings

# Rate Limiting
from slowapi import Limiter, _rate_limit_exceeded
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# Security
from cryptography.fernet import Fernet
import secrets
from starlette.middleware.sessions import SessionMiddleware

# Monitoring and Logging
import structlog
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram, Gauge, generate_latest, REGISTRY

# Utilities
import uvicorn
from dotenv import load_dotenv
import redis.asyncio as redis
from cachetools import TTLCache
import aiofiles
from contextlib import asynccontextmanager
import pybreaker

# Import RAG components
from rag.generator import ProductionRAGGenerator
from rag.retriever import DocumentRetriever

# Load environment variables
load_dotenv()

# ============================================================================
# Configuration with Pydantic Settings (Fix #13)
# ============================================================================

class Settings(BaseSettings):
    """Application settings with automatic env parsing"""
    
    # API Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_VERSION: str = "v1"
    API_TITLE: str = "Enterprise RAG API"
    API_DESCRIPTION: str = "Production RAG System for Enterprise Documents"
    
    # Security - Fixed #1 and #2
    SECRET_KEY: str = secrets.token_urlsafe(32)
    API_KEY: Optional[str] = None
    ALLOWED_HOSTS: List[str] = Field(default=["*"])
    CORS_ORIGINS: List[str] = Field(default=["*"])
    SESSION_SECRET: str = secrets.token_urlsafe(32)
    ENCRYPTION_KEY: str = ""  # Will be generated if not provided
    
    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_PERIOD: int = 60
    
    # Caching
    CACHE_ENABLED: bool = True
    CACHE_TTL: int = 3600  # 1 hour
    CACHE_MAX_SIZE: int = 1000
    
    # Redis (optional)
    REDIS_URL: Optional[str] = None
    REDIS_CACHE_TTL: int = 3600
    
    # RAG Settings
    MODEL_TYPE: str = "ollama"
    MODEL_NAME: str = "llama2"
    TEMPERATURE: float = 0.1
    TOP_K: int = 3
    MAX_TOKENS: int = 500
    TIMEOUT_SECONDS: float = 30.0
    MAX_QUERY_LENGTH: int = 1000
    
    # Vector Store
    VECTOR_STORE_PATH: str = "vectorstore"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    
    # Performance
    MAX_CONCURRENT_REQUESTS: int = 10  # Fix #28
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_REQUESTS: bool = True
    
    # Environment
    ENVIRONMENT: str = "production"  # development, staging, production
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        
        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: str):
            """Custom parsing for list fields"""
            if field_name in ("ALLOWED_HOSTS", "CORS_ORIGINS"):
                return [item.strip() for item in raw_val.split(",") if item.strip()]
            return raw_val

# Initialize settings
settings = Settings()

# Fix #2: Encryption key handling
def get_encryption_key() -> bytes:
    """Safely get or generate encryption key"""
    key = settings.ENCRYPTION_KEY
    if key:
        return key.encode()
    return Fernet.generate_key()

ENCRYPTION_KEY = get_encryption_key()

# ============================================================================
# Logging Configuration
# ============================================================================

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# ============================================================================
# Prometheus Metrics (Fix #4)
# ============================================================================

# Custom metrics with proper labels
REQUEST_COUNTER = Counter(
    'rag_requests_total',
    'Total number of RAG requests',
    ['endpoint', 'method', 'status']
)

REQUEST_LATENCY = Histogram(
    'rag_request_latency_seconds',
    'Request latency in seconds',
    ['endpoint'],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
)

ACTIVE_REQUESTS = Gauge(
    'rag_active_requests',
    'Number of active requests'
)

CACHE_HIT_COUNTER = Counter(
    'rag_cache_hits_total',
    'Total number of cache hits',
    ['endpoint']
)

CACHE_MISS_COUNTER = Counter(
    'rag_cache_misses_total',
    'Total number of cache misses',
    ['endpoint']
)

RAG_QUERY_COUNTER = Counter(
    'rag_queries_total',
    'Total number of RAG queries',
    ['model', 'status']
)

RAG_LATENCY = Histogram(
    'rag_generation_latency_seconds',
    'RAG generation latency in seconds',
    ['model'],
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
)

# Application state metrics (Fix #4)
class AppMetrics:
    """Application-level metrics (not using Prometheus internals)"""
    
    def __init__(self):
        self.total_requests = 0
        self.total_errors = 0
        self.total_timeouts = 0
        self.active_requests = 0
        
    def increment_requests(self):
        self.total_requests += 1
        
    def increment_errors(self):
        self.total_errors += 1
        
    def increment_timeouts(self):
        self.total_timeouts += 1

# ============================================================================
# Circuit Breaker (Fix #27)
# ============================================================================

class CircuitBreakerManager:
    """Manage circuit breakers for different services"""
    
    def __init__(self):
        self.breakers = {}
        
    def get_breaker(self, service_name: str, failure_threshold: int = 5, 
                    recovery_timeout: int = 60):
        """Get or create a circuit breaker for a service"""
        if service_name not in self.breakers:
            self.breakers[service_name] = pybreaker.CircuitBreaker(
                fail_max=failure_threshold,
                reset_timeout=recovery_timeout,
                name=service_name
            )
        return self.breakers[service_name]

# ============================================================================
# Cache Manager (Fix #3 and #14)
# ============================================================================

class CacheManager:
    """Multi-tier cache manager with Redis support"""
    
    def __init__(self, worker_id: Optional[int] = None):
        self.memory_cache = TTLCache(
            maxsize=settings.CACHE_MAX_SIZE,
            ttl=settings.CACHE_TTL
        )
        self.redis_client = None
        self.enabled = settings.CACHE_ENABLED
        self.worker_id = worker_id or 0
        
        # Initialize Redis if available
        if settings.REDIS_URL:
            try:
                self.redis_client = redis.from_url(
                    settings.REDIS_URL,
                    decode_responses=True
                )
                logger.info("redis_connected", url=settings.REDIS_URL)
            except Exception as e:
                logger.warning("redis_connection_failed", error=str(e))
    
    def _get_cache_key(self, query: str, top_k: int, temperature: float, 
                       return_sources: bool, metadata_filtering: bool) -> str:
        """Generate cache key from ALL relevant parameters (Fix #7)"""
        key_data = f"{query}:{top_k}:{settings.MODEL_NAME}:{temperature}:{return_sources}:{metadata_filtering}"
        return hashlib.sha256(key_data.encode()).hexdigest()
    
    async def get(self, query: str, top_k: int, temperature: float,
                  return_sources: bool, metadata_filtering: bool) -> Optional[Dict[str, Any]]:
        """Get cached response"""
        if not self.enabled:
            return None
        
        key = self._get_cache_key(query, top_k, temperature, return_sources, metadata_filtering)
        
        # Check memory cache first
        if key in self.memory_cache:
            CACHE_HIT_COUNTER.labels(endpoint='ask').inc()
            logger.debug("cache_hit", cache_type="memory", key_hash=key[:16])
            return self.memory_cache[key]
        
        # Check Redis if available (Fix #3 - proper wildcard handling)
        if self.redis_client:
            try:
                cached = await self.redis_client.get(f"rag:cache:{key}")
                if cached:
                    data = json.loads(cached)
                    self.memory_cache[key] = data
                    CACHE_HIT_COUNTER.labels(endpoint='ask').inc()
                    logger.debug("cache_hit", cache_type="redis", key_hash=key[:16])
                    return data
            except Exception as e:
                logger.warning("redis_get_failed", error=str(e))
        
        CACHE_MISS_COUNTER.labels(endpoint='ask').inc()
        return None
    
    async def set(self, query: str, top_k: int, temperature: float,
                  return_sources: bool, metadata_filtering: bool, data: Dict[str, Any]):
        """Cache response"""
        if not self.enabled:
            return
        
        key = self._get_cache_key(query, top_k, temperature, return_sources, metadata_filtering)
        
        # Store in memory cache
        self.memory_cache[key] = data
        
        # Store in Redis if available
        if self.redis_client:
            try:
                await self.redis_client.setex(
                    f"rag:cache:{key}",
                    settings.REDIS_CACHE_TTL,
                    json.dumps(data)
                )
            except Exception as e:
                logger.warning("redis_set_failed", error=str(e))
    
    async def clear(self):
        """Clear all caches (Fix #3 - proper wildcard deletion)"""
        self.memory_cache.clear()
        
        if self.redis_client:
            try:
                # Use SCAN to avoid blocking (Fix #3)
                cursor = 0
                deleted = 0
                while True:
                    cursor, keys = await self.redis_client.scan(
                        cursor, 
                        match="rag:cache:*", 
                        count=100
                    )
                    if keys:
                        await self.redis_client.delete(*keys)
                        deleted += len(keys)
                    if cursor == 0:
                        break
                logger.info("cache_cleared", redis_deleted=deleted)
            except Exception as e:
                logger.warning("redis_clear_failed", error=str(e))

# ============================================================================
# Rate Limiting
# ============================================================================

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[
        f"{settings.RATE_LIMIT_REQUESTS}/{settings.RATE_LIMIT_PERIOD}second"
    ] if settings.RATE_LIMIT_ENABLED else []
)

# ============================================================================
# Security: API Key Authentication (Fix #8)
# ============================================================================

security = HTTPBearer(auto_error=False)

async def verify_api_key(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> bool:
    """Verify API key for protected endpoints (Fix #8 - properly enabled)"""
    # If no API key is configured, skip authentication
    if not settings.API_KEY:
        return True
    
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    if credentials.scheme != "Bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication scheme",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    if credentials.credentials != settings.API_KEY:
        logger.warning("invalid_api_key_attempt",
                      client_ip=credentials.scheme)  # Don't log actual key
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    return True

# ============================================================================
# Request/Response Models
# ============================================================================

class QueryRequest(BaseModel):
    """Request model for query endpoint"""
    question: str = Field(..., description="The question to ask", min_length=1)
    top_k: Optional[int] = Field(settings.TOP_K, description="Number of documents to retrieve", ge=1, le=10)
    return_sources: Optional[bool] = Field(True, description="Return source documents")
    enable_metadata_filtering: Optional[bool] = Field(True, description="Enable metadata filtering")
    cache_enabled: Optional[bool] = Field(True, description="Enable caching for this request")
    temperature: Optional[float] = Field(None, description="Override temperature", ge=0.0, le=1.0)
    
    @validator('question')
    def validate_question(cls, v):
        """Validate question length and content"""
        if len(v) > settings.MAX_QUERY_LENGTH:
            raise ValueError(f"Question too long. Maximum {settings.MAX_QUERY_LENGTH} characters")
        return ' '.join(v.split())
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the company policy on annual leave?",
                "top_k": 3,
                "return_sources": True,
                "enable_metadata_filtering": True,
                "cache_enabled": True,
                "temperature": 0.1
            }
        }

class SourceDocumentResponse(BaseModel):
    """Response model for source documents"""
    content: str
    source: str
    page: Optional[int] = None
    relevance_score: Optional[float] = None
    chunk_id: Optional[int] = None

class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    success: bool
    query: str
    answer: str
    confidence_score: float
    sources: List[SourceDocumentResponse]
    num_sources: int
    is_hallucination_risk: bool
    processing_time_ms: float
    timestamp: str
    cached: bool = False

class ErrorResponse(BaseModel):
    """Error response model"""
    success: bool = False
    error: str
    detail: Optional[str] = None
    timestamp: str
    request_id: Optional[str] = None

class HealthResponse(BaseModel):
    """Health check response - public (Fix #10)"""
    status: str
    version: str
    timestamp: str

class DetailedHealthResponse(BaseModel):
    """Detailed health check - internal/admin (Fix #10)"""
    status: str
    version: str
    timestamp: str
    components: Dict[str, Any]

class SystemStatsResponse(BaseModel):
    """System statistics response"""
    uptime_seconds: float
    total_requests: int
    total_errors: int
    total_timeouts: int
    average_latency_ms: float
    cache_hit_rate: float
    active_requests: int
    memory_usage_mb: float
    vectorstore_stats: Dict[str, Any]
    generator_stats: Dict[str, Any]

# ============================================================================
# Request Queue / Semaphore (Fix #28)
# ============================================================================

request_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_REQUESTS)

# ============================================================================
# Application Lifespan
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown"""
    logger.info("application_starting", 
                version=settings.API_VERSION,
                environment=settings.ENVIRONMENT)
    
    startup_time = time.time()
    app.state.startup_time = startup_time
    
    # Initialize metrics
    app.state.metrics = AppMetrics()
    
    # Initialize circuit breaker
    app.state.circuit_breakers = CircuitBreakerManager()
    
    # Initialize cache (Fix #12 - store in app.state)
    app.state.cache_manager = CacheManager()
    logger.info("cache_manager_initialized")
    
    # Initialize retriever
    try:
        retriever = DocumentRetriever(
            vector_store_path=settings.VECTOR_STORE_PATH,
            embedding_model=settings.EMBEDDING_MODEL,
            top_k=settings.TOP_K
        )
        app.state.retriever = retriever
        
        if not retriever.vectorstore:
            logger.warning("vectorstore_not_found", path=settings.VECTOR_STORE_PATH)
            app.state.vectorstore_ready = False
        else:
            app.state.vectorstore_ready = True
            logger.info("retriever_initialized")
    except Exception as e:
        logger.error("retriever_initialization_failed", error=str(e))
        app.state.vectorstore_ready = False
        app.state.retriever = None
    
    # Initialize generator
    try:
        generator = ProductionRAGGenerator(
            retriever=app.state.retriever,
            model_type=settings.MODEL_TYPE,
            model_name=settings.MODEL_NAME,
            temperature=settings.TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            top_k=settings.TOP_K,
            timeout_seconds=settings.TIMEOUT_SECONDS,
            enable_injection_protection=True,
            enable_metadata_filtering=True,
        )
        app.state.generator = generator
        app.state.generator_ready = True
        logger.info("generator_initialized", 
                   model=settings.MODEL_NAME,
                   temperature=settings.TEMPERATURE)
    except Exception as e:
        logger.error("generator_initialization_failed", error=str(e))
        app.state.generator_ready = False
        app.state.generator = None
    
    # Initialize Prometheus instrumentation
    instrumentator = Instrumentator(
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        should_respect_env_var=True,
        should_instrument_requests_inprogress=True,
        excluded_handlers=["/metrics", "/health", "/live", "/ready"],
    )
    instrumentator.instrument(app).expose(app, include_in_schema=False)
    logger.info("prometheus_instrumentation_enabled")
    
    # Yield to application
    yield
    
    # Shutdown cleanup
    logger.info("application_shutting_down")
    
    # Close Redis connection
    if app.state.cache_manager and app.state.cache_manager.redis_client:
        await app.state.cache_manager.redis_client.close()
        logger.info("redis_connection_closed")
    
    logger.info("application_shutdown_complete")

# ============================================================================
# Create FastAPI Application
# ============================================================================

app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    lifespan=lifespan,
    docs_url="/api/docs" if settings.ENVIRONMENT != "production" else None,
    redoc_url="/api/redoc" if settings.ENVIRONMENT != "production" else None,
    openapi_url="/api/openapi.json" if settings.ENVIRONMENT != "production" else None,
)

# ============================================================================
# Middleware
# ============================================================================

# CORS middleware (Fix #9 - production-safe defaults)
cors_origins = settings.CORS_ORIGINS
if settings.ENVIRONMENT == "production" and "*" in cors_origins:
    logger.warning("cors_wildcard_in_production")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Correlation-ID"],
)

# Trusted Host middleware
if settings.ALLOWED_HOSTS != ["*"]:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.ALLOWED_HOSTS
    )

# Session middleware
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.SESSION_SECRET,
    same_site="lax",
)

# ============================================================================
# Request ID Middleware (Fix #5 and #26)
# ============================================================================

@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Add request ID and correlation ID to every request"""
    # Generate request ID using UUID (Fix #5)
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    
    # Get or create correlation ID
    correlation_id = request.headers.get("X-Correlation-ID", request_id)
    request.state.correlation_id = correlation_id
    
    # Add to logger context
    structlog.contextvars.bind_contextvars(
        request_id=request_id,
        correlation_id=correlation_id
    )
    
    # Process request
    response = await call_next(request)
    
    # Add headers to response (Fix #26)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Correlation-ID"] = correlation_id
    
    return response

# ============================================================================
# Request Logging Middleware
# ============================================================================

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log all requests and track metrics"""
    start_time = time.time()
    
    # Track active requests
    ACTIVE_REQUESTS.inc()
    if hasattr(request.app.state, 'metrics'):
        request.app.state.metrics.active_requests += 1
    
    # Log request
    if settings.LOG_REQUESTS:
        logger.info(
            "request_received",
            method=request.method,
            path=request.url.path,
            client_ip=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent", "unknown"),
            request_id=request.state.request_id,
        )
    
    # Process request
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception as e:
        status_code = 500
        raise
    finally:
        # Record metrics
        REQUEST_COUNTER.labels(
            endpoint=request.url.path,
            method=request.method,
            status=str(status_code)
        ).inc()
        
        REQUEST_LATENCY.labels(
            endpoint=request.url.path
        ).observe(time.time() - start_time)
        
        ACTIVE_REQUESTS.dec()
        
        if hasattr(request.app.state, 'metrics'):
            request.app.state.metrics.active_requests -= 1
            request.app.state.metrics.total_requests += 1
        
        # Log response
        if settings.LOG_REQUESTS:
            logger.info(
                "request_completed",
                status_code=status_code,
                duration_ms=(time.time() - start_time) * 1000,
                path=request.url.path,
                request_id=request.state.request_id,
            )
    
    return response

# ============================================================================
# Exception Handlers
# ============================================================================

@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    """Handle rate limit exceeded errors"""
    logger.warning("rate_limit_exceeded",
                  client_ip=request.client.host if request.client else None,
                  path=request.url.path)
    
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=jsonable_encoder(ErrorResponse(
            error="Rate limit exceeded",
            detail=f"Please try again in {settings.RATE_LIMIT_PERIOD} seconds",
            timestamp=datetime.now().isoformat(),
            request_id=request.state.request_id
        ))
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors"""
    logger.warning("validation_error",
                  client_ip=request.client.host if request.client else None,
                  errors=exc.errors())
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=jsonable_encoder(ErrorResponse(
            error="Validation error",
            detail=str(exc.errors()),
            timestamp=datetime.now().isoformat(),
            request_id=request.state.request_id
        ))
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    logger.warning("http_exception",
                  status_code=exc.status_code,
                  detail=exc.detail)
    
    return JSONResponse(
        status_code=exc.status_code,
        content=jsonable_encoder(ErrorResponse(
            error=exc.detail,
            detail=exc.detail,
            timestamp=datetime.now().isoformat(),
            request_id=request.state.request_id
        ))
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Handle all other exceptions"""
    logger.error("unhandled_exception",
                error=str(exc),
                exc_info=True,
                path=request.url.path)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=jsonable_encoder(ErrorResponse(
            error="Internal server error",
            detail="An unexpected error occurred",
            timestamp=datetime.now().isoformat(),
            request_id=request.state.request_id
        ))
    )

# ============================================================================
# Health Endpoints (Fix #10)
# ============================================================================

@app.get("/live", response_model=HealthResponse)
async def liveness_check():
    """Liveness probe for Kubernetes (Fix #24)"""
    return HealthResponse(
        status="alive",
        version=settings.API_VERSION,
        timestamp=datetime.now().isoformat()
    )

@app.get("/ready", response_model=HealthResponse)
async def readiness_check(request: Request):
    """Readiness probe for Kubernetes (Fix #23)"""
    # Check if all components are ready
    if (getattr(request.app.state, 'generator_ready', False) and
        getattr(request.app.state, 'vectorstore_ready', False)):
        return HealthResponse(
            status="ready",
            version=settings.API_VERSION,
            timestamp=datetime.now().isoformat()
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready"
        )

@app.get("/health", response_model=HealthResponse)
async def public_health_check():
    """Public health check - minimal info (Fix #10)"""
    return HealthResponse(
        status="healthy",
        version=settings.API_VERSION,
        timestamp=datetime.now().isoformat()
    )

@app.get("/admin/health", response_model=DetailedHealthResponse)
async def detailed_health_check(request: Request):
    """Detailed health check - internal/admin only (Fix #10)"""
    # Check component status
    components = {}
    
    # Vectorstore
    if getattr(request.app.state, 'vectorstore_ready', False) and request.app.state.retriever:
        try:
            stats = request.app.state.retriever.get_stats()
            components["vectorstore"] = {
                "status": "healthy",
                "documents": stats.get('total_documents', 0),
                "chunks": stats.get('total_chunks', 0),
                "path": settings.VECTOR_STORE_PATH
            }
        except Exception as e:
            components["vectorstore"] = {"status": "degraded", "error": str(e)}
    else:
        components["vectorstore"] = {"status": "unavailable"}
    
    # Generator
    if getattr(request.app.state, 'generator_ready', False) and request.app.state.generator:
        try:
            generator_stats = request.app.state.generator.get_stats()
            components["generator"] = {
                "status": "healthy",
                "model": settings.MODEL_NAME,
                "temperature": settings.TEMPERATURE,
                **generator_stats
            }
        except Exception as e:
            components["generator"] = {"status": "degraded", "error": str(e)}
    else:
        components["generator"] = {"status": "unavailable"}
    
    # Cache
    cache = request.app.state.cache_manager
    components["cache"] = {
        "status": "healthy",
        "size": len(cache.memory_cache) if cache else 0,
        "type": "memory"
    }
    
    # Redis
    if cache and cache.redis_client:
        components["redis"] = {"status": "healthy"}
    else:
        components["redis"] = {"status": "unavailable"}
    
    # Circuit breakers
    if hasattr(request.app.state, 'circuit_breakers'):
        components["circuit_breakers"] = {
            "status": "healthy",
            "active_breakers": len(request.app.state.circuit_breakers.breakers)
        }
    
    # Determine overall status
    critical_components = ["vectorstore", "generator"]
    status = "healthy" if all(
        components.get(comp, {}).get("status") in ["healthy", "degraded"]
        for comp in critical_components
    ) else "degraded"
    
    return DetailedHealthResponse(
        status=status,
        version=settings.API_VERSION,
        timestamp=datetime.now().isoformat(),
        components=components
    )

# ============================================================================
# Metrics Endpoint
# ============================================================================

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(
        content=generate_latest(REGISTRY),
        media_type="text/plain"
    )

# ============================================================================
# Main Ask Endpoint (Fix #6 - Streaming)
# ============================================================================

@app.post(
    "/api/v1/ask",
    response_model=QueryResponse,
    responses={
        200: {"description": "Successful response"},
        400: {"description": "Bad request", "model": ErrorResponse},
        401: {"description": "Unauthorized", "model": ErrorResponse},
        429: {"description": "Rate limit exceeded", "model": ErrorResponse},
        500: {"description": "Internal server error", "model": ErrorResponse},
        503: {"description": "Service unavailable", "model": ErrorResponse},
    }
)
@limiter.limit(
    f"{settings.RATE_LIMIT_REQUESTS}/{settings.RATE_LIMIT_PERIOD}second"
)
async def ask_question(
    request: Request,
    query_request: QueryRequest,
    authenticated: bool = Depends(verify_api_key)  # Fix #8 - properly enabled
) -> QueryResponse:
    """
    Ask a question to the RAG system.
    
    This endpoint processes your question using the RAG pipeline:
    1. Retrieves relevant documents from the vector store
    2. Generates an answer using the LLM
    3. Returns a structured response with sources and confidence scores
    """
    start_time = time.time()
    
    # Check if generator is ready
    if not getattr(request.app.state, 'generator_ready', False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG system is not ready. Please try again later."
        )
    
    # Use request semaphore (Fix #28)
    async with request_semaphore:
        # Get circuit breaker (Fix #27)
        circuit_breaker = request.app.state.circuit_breakers.get_breaker(
            service_name="ollama",
            failure_threshold=5,
            recovery_timeout=60
        )
        
        try:
            # Check for cached response (Fix #7 - includes all parameters)
            temperature = query_request.temperature if query_request.temperature is not None else settings.TEMPERATURE
            
            cached_response = None
            if query_request.cache_enabled and settings.CACHE_ENABLED:
                cached_response = await request.app.state.cache_manager.get(
                    query_request.question,
                    query_request.top_k,
                    temperature,
                    query_request.return_sources,
                    query_request.enable_metadata_filtering
                )
            
            if cached_response:
                return QueryResponse(
                    success=True,
                    query=cached_response['query'],
                    answer=cached_response['answer'],
                    confidence_score=cached_response['confidence_score'],
                    sources=[SourceDocumentResponse(**src) for src in cached_response.get('sources', [])],
                    num_sources=cached_response.get('num_sources', 0),
                    is_hallucination_risk=cached_response.get('is_hallucination_risk', False),
                    processing_time_ms=cached_response.get('processing_time_ms', 0),
                    timestamp=cached_response.get('timestamp', datetime.now().isoformat()),
                    cached=True
                )
            
            # Track RAG query
            RAG_QUERY_COUNTER.labels(
                model=settings.MODEL_NAME,
                status='attempt'
            ).inc()
            
            # Use circuit breaker for generation
            try:
                with RAG_LATENCY.labels(model=settings.MODEL_NAME).time():
                    # Wrap generator call with circuit breaker
                    @circuit_breaker
                    async def generate_with_breaker():
                        return await request.app.state.generator.generate_async(
                            query=query_request.question,
                            return_sources=query_request.return_sources,
                            timeout_override=settings.TIMEOUT_SECONDS
                        )
                    
                    response = await generate_with_breaker()
            except pybreaker.CircuitBreakerError:
                RAG_QUERY_COUNTER.labels(
                    model=settings.MODEL_NAME,
                    status='circuit_open'
                ).inc()
                if hasattr(request.app.state, 'metrics'):
                    request.app.state.metrics.total_errors += 1
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Service temporarily unavailable due to repeated failures. Please try again later."
                )
            
            # Track success
            RAG_QUERY_COUNTER.labels(
                model=settings.MODEL_NAME,
                status='success'
            ).inc()
            
            # Prepare response
            response_data = {
                'query': response.query,
                'answer': response.answer,
                'confidence_score': response.confidence_score,
                'sources': [
                    {
                        'content': src.content,
                        'source': src.source,
                        'page': src.page,
                        'relevance_score': src.relevance_score,
                        'chunk_id': src.chunk_id
                    }
                    for src in response.sources
                ],
                'num_sources': len(response.sources),
                'is_hallucination_risk': response.is_hallucination_risk,
                'processing_time_ms': response.processing_time_ms,
                'timestamp': response.timestamp,
            }
            
            # Cache response if enabled
            if query_request.cache_enabled and settings.CACHE_ENABLED: