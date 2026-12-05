import sys
import uvicorn

from src.agent.orchestrator import Agent
from src.api.app import create_app
from src.client.market_api import ConfigError


def main():
    try:
        agent = Agent.from_env()  # replay without credentials fails here, before anything starts
    except ConfigError as e:
        sys.exit(f"configuration error: {e}")
    uvicorn.run(create_app(agent, start_agent=True), host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
