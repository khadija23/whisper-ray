import time
import asyncio
from typing import List
from logger import app_logger as logger

class WorkerPool:
    """
    A pool of workers that uses an adaptive load balancing strategy.
    It prioritizes workers with the lowest average processing time.
    """
    def __init__(self, workers: List, num_workers: int):
        self.workers = workers
        self.num_workers = num_workers
        
        # Use a PriorityQueue to get the fastest worker first.
        # Lower avg_time means higher priority.
        self.available_workers = asyncio.PriorityQueue()
        self.worker_stats = {}
        self.stats_lock = asyncio.Lock()
        
        # Initialize all workers with the same priority
        for i, worker in enumerate(self.workers):
            worker_id = f"worker_{i}"
            # Initial priority is 0, representing no tasks processed yet.
            self.available_workers.put_nowait((0.0, i, worker, worker_id))
            self.worker_stats[worker_id] = {
                "requests_count": 0,
                "total_time": 0.0,
                "avg_time": 0.0,
                "last_used": None,
                "current_load": 0,
                "errors": 0,
            }
    
    async def get_worker(self, timeout=10):
        """
        Gets the best available worker (the one with the lowest avg_time).
        """
        try:
            priority, worker_idx, worker, worker_id = await asyncio.wait_for(
                self.available_workers.get(), timeout=timeout
            )
            logger.debug(f"Worker {worker_id} acquired with priority (avg_time): {priority:.4f}s")
            return worker_idx, worker, worker_id
        except asyncio.TimeoutError:
            raise Exception("All workers are busy - timeout reached")

    async def release_worker(self, worker_idx, worker, worker_id, request_time, success=True):
        """
        Releases a worker back to the pool, updating its stats and priority.
        """
        async with self.stats_lock:
            stats = self.worker_stats[worker_id]
            stats["requests_count"] += 1
            stats["total_time"] += request_time
            
            if stats["requests_count"] > 0:
                stats["avg_time"] = stats["total_time"] / stats["requests_count"]
                
            stats["last_used"] = time.time()
            stats["current_load"] = max(0, stats["current_load"] - 1)
            
            if not success:
                stats["errors"] += 1
            
            # The new priority is the worker's average processing time
            new_priority = stats["avg_time"]

        # Put the worker back in the queue with its updated priority
        await self.available_workers.put((new_priority, worker_idx, worker, worker_id))
        
        logger.debug(
            f"Worker {worker_id} released. New priority (avg_time): {new_priority:.4f}s. "
            f"Available workers: {self.available_workers.qsize()}"
        )
        
    async def get_stats(self):
        """Returns a snapshot of the worker pool's statistics."""
        async with self.stats_lock:
            worker_details_copy = dict(self.worker_stats)

        return {
            "available_workers": self.available_workers.qsize(),
            "busy_workers": self.num_workers - self.available_workers.qsize(),
            "load_balancing_strategy": "adaptive (fastest worker first)",
            "worker_details": worker_details_copy,
        }
