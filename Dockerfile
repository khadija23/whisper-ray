FROM nvidia/cuda:12.1.0-base-ubuntu22.04 

RUN apt-get update -y \
    && apt-get install -y python3-pip

RUN ldconfig /usr/local/cuda-12.1/compat/

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir fastapi && \
    pip install --no-cache-dir uvicorn && \
    pip install --no-cache-dir piper-tts && \
    pip install --no-cache-dir onnxruntime-gpu && \
    pip install --no-cache-dir "ray[serve]" && \
    pip install --no-cache-dir pydantic-settings && \
    pip install --no-cache-dir "typer[all]" && \
    pip install --no-cache-dir click && \
    pip install --no-cache-dir loguru && \
    pip install --no-cache-dir torch

# Copy the rest of the application code
COPY . .

# Copy the start script and make it executable
COPY start.sh /start.sh
RUN chmod +x /start.sh

#EXPOSE 8000

# Set the entrypoint to our start script
ENTRYPOINT ["/start.sh"]

# The command to run. This will be passed as arguments to the entrypoint.
CMD ["--workers", "10", "--cpus", "1.3", "--gpus", "0.1"]
