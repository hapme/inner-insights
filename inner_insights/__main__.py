"""Start the local app: uv run python -m inner_insights."""
import argparse
import uvicorn

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--host", choices=["127.0.0.1", "localhost", "0.0.0.0"], default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
uvicorn.run("inner_insights.app:app", host=args.host, port=args.port,
            workers=1, access_log=False, log_level="info")
