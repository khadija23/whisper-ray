import re
import io
import ray
import wave
import time
import torch
import base64
import warnings
import onnxruntime
#from piper import PiperVoice
from typing import Dict, List
from pathlib import Path

# Disable warnings
warnings.filterwarnings("ignore")



@ray.remote
class WolofASRWorker:
    def __init__(self, model_path: Path, config_path: Path, use_cuda: bool = True):
        """Initialize the TTS worker with model loading"""
        # Logger must be initialized inside the worker to be pickle-safe for Ray.
        from logger import app_logger
        self.logger = app_logger

        self.model_path  = model_path
        self.config_path = config_path
        self.model       = None
        
        # A worker will use CUDA only if it's available AND requested
        self.use_cuda = use_cuda and torch.cuda.is_available()
        if use_cuda and not self.use_cuda:
            self.logger.warning("CUDA requested but not available. Falling back to CPU.")
        
        self._load_model()
    
    def _load_model(self):
        start_time = time.time()
        worker_id = ray.get_runtime_context().get_actor_id()
        self.logger.info(f"🔄 Worker {worker_id} loading Piper model (CUDA: {self.use_cuda})...")
        
        self.model = PiperVoice.load(
            model_path=str(self.model_path),
            config_path=str(self.config_path),
            use_cuda=self.use_cuda
        )
        
        load_time = time.time() - start_time
        self.logger.info(f"✅ Worker {worker_id} loaded model in {load_time:.3f}s")
    
    def remove_emojis(self, text: str) -> str:
        """Remove emojis from text using a compiled regex."""
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F700-\U0001F77F"  # alchemical symbols
            "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
            "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
            "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
            "\U0001FA00-\U0001FA6F"  # Chess Symbols
            "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
            "\U00002702-\U000027B0"  # Dingbats
            "\U000024C2-\U0001F251" 
            "]+", flags=re.UNICODE
        )
        return emoji_pattern.sub(r'', text)
        
    def infer(self, text: str) -> Dict:
        """Run TTS inference on a single text (Buffer WAV approach)"""
        inference_start = time.time()
        
        try:
            if not text or not text.strip():
                raise ValueError("Input text cannot be empty.")
            
            clean_text = self.remove_emojis(text)
            
            with io.BytesIO() as wav_buffer:
                synthesis_start = time.time()
                
                with wave.open(wav_buffer, "wb") as wav_file:
                    self.model.synthesize_wav(clean_text, wav_file)
                
                synthesis_time = time.time() - synthesis_start
                wav_data = wav_buffer.getvalue()
                
                if not wav_data:
                    raise RuntimeError("TTS model produced empty audio data.")
                
                wav_base64 = base64.b64encode(wav_data).decode('utf-8')
                
                return {
                    "text": clean_text,
                    "audio": wav_base64,
                    "synthesis_time": synthesis_time,
                    "total_inference_time": time.time() - inference_start,
                    "audio_size_bytes": len(wav_data)
                }
            
        except (ValueError, RuntimeError) as e:
            self.logger.error(f"⚠️ Synthesis error: {e}")
            raise
    
    
def create_workers(
    model_path: Path, 
    config_path: Path, 
    num_workers: int,
    num_cpus: float,
    num_gpus: float
) -> List:
    """
    Creates Ray workers with dynamically allocated resources.
    """
    from logger import app_logger as logger # Local import for main process logging
    
    logger.info(
        f"🚀 Creating {num_workers} TTS workers "
        f"({num_cpus} CPUs/worker, {num_gpus} GPUs/worker)..."
    )
    
    workers = []
    for _ in range(num_workers):
        # Dynamically allocate resources using the .options() method
        worker = (
            WolofTTSWorker.options(num_cpus=num_cpus, num_gpus=num_gpus)
            .remote(model_path, config_path)
        )
        workers.append(worker)
        
    logger.info(f"✅ Created {num_workers} workers.")
    return workers
