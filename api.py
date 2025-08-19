import os
import time
import uvicorn
import typer
import ray
from tts import create_workers
from config import settings
from logger import app_logger as logger
from worker_pool import WorkerPool
from pydantic import BaseModel, Field
from typing import Dict, Optional
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status


# Global variable for the worker pool
worker_pool: Optional[WorkerPool] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager to initialize Ray and the worker pool.
    """
    global worker_pool

    logger.info("🚀 Initializing TTS API with adaptive worker pool...")
    try:
        # Pass dynamic resource allocation to the worker creation function
        workers = create_workers(
            settings.MODEL_PATH, 
            settings.CONFIG_PATH, 
            settings.NUM_WORKERS,
            settings.NUM_CPUS_PER_WORKER,
            settings.NUM_GPUS_PER_WORKER
        )
        worker_pool = WorkerPool(workers, settings.NUM_WORKERS)
        logger.info(f"✅ {settings.NUM_WORKERS} TTS workers created with adaptive load balancing.")
        
    except Exception as e:
        logger.critical(f"❌ Failed to initialize worker pool: {e}", exc_info=True)
        raise
    
    yield
    
    logger.info("🔄 Shutting down workers...")
    worker_pool = None
    ray.shutdown()
    logger.info("✅ Workers and Ray connection shut down gracefully.")

# Create FastAPI app
app = FastAPI(
    title="SONATEL WOLOF TTS API",
    description="A Wolof Text-to-Speech service for SONATEL voicebot.",
    version="3.2.0",
    lifespan=lifespan
)

# Pydantic Models
class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Text to synthesize")

class TTSResponse(BaseModel):
    text: str
    audio: str
    synthesis_time: float
    total_inference_time: float
    audio_size_bytes: int
    worker_id: str
    queue_time: float

class HealthResponse(BaseModel):
    status: str
    workers_count: int
    workers_stats: Dict

# API Endpoints
@app.get("/", response_model=Dict)
async def root():
    return {
        "service": "SONATEL WOLOF TTS API",
        "version": "3.2.0",
        "status": "running",
        "workers": settings.NUM_WORKERS,
        "cpus_per_worker": settings.NUM_CPUS_PER_WORKER,
        "gpus_per_worker": settings.NUM_GPUS_PER_WORKER,
    }
    
# Health check endpoint; required for Runpod to monitor worker health
@app.get("/ping")
async def health_check():
    return {"status": "healthy"}

@app.post("/synthesize", response_model=TTSResponse)
async def synthesize_speech(request: TTSRequest):
    """
    Synthesizes text using the adaptive worker pool.
    """
    result = None
    
    if not worker_pool:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service not available")
    
    request_time = 0
    worker_info = None
    start_time = time.time()
    
    try:
        worker_idx, worker, worker_id = await worker_pool.get_worker()
        worker_info = (worker_idx, worker, worker_id) # Store for release
        
        queue_time = time.time() - start_time
        logger.info(f"🎯 Request assigned to {worker_id} (queue: {queue_time:.3f}s)")
        
        async with worker_pool.stats_lock:
            worker_pool.worker_stats[worker_id]["current_load"] += 1
        
        synthesis_start = time.time()
        result = await worker.infer.remote(request.text)
        request_time = time.time() - synthesis_start

        logger.info(f"✅ Synthesis by {worker_id} finished in {request_time:.3f}s.")
        
        return TTSResponse(**result, worker_id=worker_id, queue_time=queue_time)
            
    except Exception as e:
        logger.error(f"❌ Synthesis error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Speech synthesis failed: {str(e)}"
        )
    
    finally:
        if worker_info:
            await worker_pool.release_worker(
                worker_info[0], 
                worker_info[1], 
                worker_info[2], 
                request_time, 
                success=isinstance(result, dict)
            )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    if not worker_pool:
        return HealthResponse(status="unhealthy", workers_count=0, workers_stats={})
    
    stats = await worker_pool.get_stats()
    return HealthResponse(
        status="healthy" if stats["available_workers"] > 0 else "degraded",
        workers_count=settings.NUM_WORKERS,
        workers_stats=stats
    )

@app.get("/stats")
async def get_detailed_stats():
    if not worker_pool:
        return {"error": "Worker pool not available"}
    stats = await worker_pool.get_stats()
    return {"worker_pool_stats": stats}

@app.post("/workers/reset-stats")
async def reset_worker_stats():
    # Note: This only resets stats, not the priority queue state.
    # A full restart is required for a clean priority queue.
    if worker_pool:
        async with worker_pool.stats_lock:
            for stats in worker_pool.worker_stats.values():
                stats.update({
                    "requests_count": 0, "total_time": 0.0, "avg_time": 0.0,
                    "last_used": None, "current_load": 0, "errors": 0
                })
        return {"message": "Worker stats have been reset."}
    return {"error": "Worker pool not available"}

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"🚨 Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error", "detail": str(exc)}
    )

cli = typer.Typer()

@cli.command()
def main(
    workers: int = typer.Option(settings.NUM_WORKERS, "--workers", "-w", help="Number of TTS workers to create."),
    cpus: float = typer.Option(settings.NUM_CPUS_PER_WORKER, "--cpus", help="CPUs to allocate per worker."),
    gpus: float = typer.Option(settings.NUM_GPUS_PER_WORKER, "--gpus", help="GPUs to allocate per worker."),
):
    """
    Run the Adaptive TTS API server.
    """
    # Update settings with values from CLI
    settings.NUM_WORKERS = workers
    settings.NUM_CPUS_PER_WORKER = cpus
    settings.NUM_GPUS_PER_WORKER = gpus
    
    port = int(os.getenv("PORT", f"{settings.PORT}"))

    logger.info("🎤 Starting SONATEL WOLOF TTS API...")
    logger.info(f"📊 Config: {settings.NUM_WORKERS} workers, {settings.NUM_CPUS_PER_WORKER} CPUs/w, {settings.NUM_GPUS_PER_WORKER} GPUs/w.")
    logger.info(f"🌐 Interface: http://{settings.HOST}:{port}")
    
    uvicorn.run(
        app,
        host=settings.HOST,
        port=port,
        #workers=settings.UVICORN_WORKERS,
        #log_config=None,
        #use_colors=True,
    )

if __name__ == "__main__":
    cli()
