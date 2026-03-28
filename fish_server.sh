#!/bin/bash
# Start the Fish Speech 1.5 API server for voice cloning.
# Uses Apple Silicon MPS acceleration.
#
# Usage:
#   ./fish_server.sh            # start server on port 8080
#   ./fish_server.sh --port 9090
#   ./fish_server.sh --device cpu   # force CPU (slower)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FISH_DIR="$SCRIPT_DIR/fish-speech"
VENV="$SCRIPT_DIR/fish-venv/bin/activate"

if [ ! -f "$VENV" ]; then
    echo "Error: fish-venv not found. Run setup.sh first."
    exit 1
fi

source "$VENV"
cd "$FISH_DIR"

echo "Starting Fish Speech 1.5 server..."
echo "Port: 8080  Device: mps (Apple Silicon)"
echo "Press Ctrl+C to stop."
echo ""

python -m tools.api_server \
    --device mps \
    --llama-checkpoint-path checkpoints/fish-speech-1.5 \
    --decoder-checkpoint-path checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth \
    "$@"
