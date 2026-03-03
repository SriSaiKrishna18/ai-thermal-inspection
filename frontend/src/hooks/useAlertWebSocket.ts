/**
 * WebSocket hook for real-time alert streaming.
 */
import { useEffect, useRef, useState, useCallback } from 'react';

export interface ThermalAlert {
    type: string;
    equipment_id: string;
    severity: 'warning' | 'critical' | 'emergency';
    severity_score: number;
    max_temperature: number;
    delta_from_baseline: number;
    message: string;
    timestamp: string;
}

const WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000';

export function useAlertWebSocket() {
    const [alerts, setAlerts] = useState<ThermalAlert[]>([]);
    const [connected, setConnected] = useState(false);
    const wsRef = useRef<WebSocket | null>(null);
    const reconnectRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    const connect = useCallback(() => {
        try {
            const ws = new WebSocket(`${WS_URL}/ws/alerts`);
            wsRef.current = ws;

            ws.onopen = () => {
                setConnected(true);
                // Start heartbeat
                const ping = setInterval(() => {
                    if (ws.readyState === WebSocket.OPEN) ws.send('ping');
                }, 30000);
                ws.addEventListener('close', () => clearInterval(ping));
            };

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    if (data.type === 'thermal_alert') {
                        setAlerts(prev => [data, ...prev].slice(0, 100)); // keep last 100
                    }
                } catch { /* ignore non-JSON */ }
            };

            ws.onclose = () => {
                setConnected(false);
                // Auto-reconnect after 3s
                reconnectRef.current = setTimeout(connect, 3000);
            };

            ws.onerror = () => ws.close();
        } catch {
            reconnectRef.current = setTimeout(connect, 5000);
        }
    }, []);

    useEffect(() => {
        connect();
        return () => {
            wsRef.current?.close();
            if (reconnectRef.current) clearTimeout(reconnectRef.current);
        };
    }, [connect]);

    const clearAlerts = useCallback(() => setAlerts([]), []);

    return { alerts, connected, clearAlerts };
}
