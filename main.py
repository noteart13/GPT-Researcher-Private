from dotenv import load_dotenv
import logging
from pathlib import Path

# Create logs directory if it doesn't exist
logs_dir = Path("logs")
logs_dir.mkdir(exist_ok=True)

import sys

# Configure stdout and stderr to use utf-8 encoding
if sys.stdout and hasattr(sys.stdout, 'reconfigure') and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure') and sys.stderr.encoding.lower() != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        # File handler for general application logs
        logging.FileHandler('logs/app.log', encoding='utf-8'),
        # Stream handler for console output
        logging.StreamHandler()
    ]
)

# Suppress noisy third-party logs; keep app/research logs visible.
for noisy_logger in (
    "ddgs",
    "fontTools",
    "fontTools.subset",
    "fontTools.ttLib",
    "huggingface_hub",
    "httpcore",
    "httpx",
    "primp",
    "sentence_transformers",
    "transformers",
):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

# Create logger instance
logger = logging.getLogger(__name__)

load_dotenv()

from backend.server.app import app

if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
