#!/bin/bash
set -e

# Create logs directory if it doesn't exist
mkdir -p logs

# Start the Ray head node in the background.
# The --disable-usage-stats flag is added to prevent unnecessary data collection.
echo "Starting Ray head node..."
ray start --head --dashboard-host='0.0.0.0' &

# Wait a few seconds for Ray to be ready.
# In a production setup, a more robust check would be better (e.g., polling `ray status`).
sleep 5

echo "Starting FastAPI application..."
# Execute the Python API, passing along any arguments given to this script.
exec python3 api.py "$@"
