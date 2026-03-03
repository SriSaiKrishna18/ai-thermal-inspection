"""
backend.routers.ws
==================
WebSocket endpoints for real-time data streaming.
"""

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.websocket import manager

logger = logging.getLogger(__name__)

router = APIRouter(tags=["WebSocket"])


@router.websocket("/ws/alerts")
async def alerts_websocket(websocket: WebSocket):
    """
    WebSocket endpoint for real-time thermal alert streaming.

    Clients connect here to receive live alerts as they are generated
    by the inference pipeline. Messages are JSON-encoded with format:

    {
        "type": "thermal_alert",
        "equipment_id": "...",
        "severity": "warning|critical|emergency",
        "severity_score": 65.2,
        "max_temperature": 82.3,
        "delta_from_baseline": 22.1,
        "message": "...",
        "timestamp": "2025-01-15T10:30:00Z"
    }
    """
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive and handle client messages
            data = await websocket.receive_text()
            # Echo heartbeat
            if data == "ping":
                await manager.send_personal({"type": "pong"}, websocket)
            elif data == "status":
                await manager.send_personal(
                    {"type": "status", "active_connections": manager.active_count},
                    websocket,
                )
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)


@router.websocket("/ws/inference/{inspection_id}")
async def inference_progress_websocket(
    websocket: WebSocket,
    inspection_id: str,
):
    """
    WebSocket endpoint for tracking inference pipeline progress.

    Sends progress updates as the pipeline runs:
    {
        "type": "inference_progress",
        "inspection_id": "...",
        "step": "preprocessing|detection|segmentation|severity",
        "progress": 35,
        "message": "Running component detection..."
    }
    """
    await manager.connect(websocket)
    try:
        # Send initial status
        await manager.send_personal(
            {
                "type": "inference_progress",
                "inspection_id": inspection_id,
                "step": "queued",
                "progress": 0,
                "message": "Inference task queued...",
            },
            websocket,
        )

        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await manager.send_personal({"type": "pong"}, websocket)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"Inference WS error: {e}")
        manager.disconnect(websocket)
