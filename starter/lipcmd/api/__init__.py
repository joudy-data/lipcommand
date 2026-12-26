"""The HTTP layer. Start it with:

uv run python -m uvicorn lipcmd.api:create_app --factory
"""

from lipcmd.api.app import create_app

__all__ = ["create_app"]
