"""
backend.websocket
==================
WebSocket connection manager for real-time alert streaming.

Manages connected clients and broadcasts thermal alerts in real-time.
Supports authenticated and anonymous connections.
"""

import json
import logging
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


class ConnectionManager:
    """
    Manages WebSocket connections for real-time alert broadcasting.

    Supports:
      - Multiple concurrent client connections
      - Per-client message sending
      - Broadcast to all connected clients
      - Graceful disconnect handling
    """

    def __init__(self):
        self._active: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        self._active.append(websocket)
        logger.info(f"WebSocket connected. Active: {len(self._active)}")

    def disconnect(self, websocket: WebSocket):
        """Remove a disconnected WebSocket."""
        if websocket in self._active:
            self._active.remove(websocket)
        logger.info(f"WebSocket disconnected. Active: {len(self._active)}")

    async def send_personal(self, message: dict, websocket: WebSocket):
        """Send a message to a specific client."""
        try:
            await websocket.send_json(message)
        except Exception as e:
            logger.warning(f"Failed to send personal message: {e}")
            self.disconnect(websocket)

    async def broadcast(self, message: dict):
        """Broadcast a message to all connected clients."""
        disconnected = []
        for ws in self._active:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.append(ws)

        for ws in disconnected:
            self.disconnect(ws)

    @property
    def active_count(self) -> int:
        return len(self._active)


# Singleton manager
manager = ConnectionManager()
