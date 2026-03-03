/**
 * Alerts page — Real-time alert feed with severity filtering,
 * acknowledge/resolve actions, and timeline view.
 */
import { useState } from 'react';
import {
    AlertTriangle, Bell, Check, CheckCircle2, Clock,
    Shield, Zap
} from 'lucide-react';
import { useAlertWebSocket } from '../hooks/useAlertWebSocket';
import './Alerts.css';

const mockAlerts = [
    { id: 'a1', equipment: 'Compressor K2', equipmentId: 'eq-006', severity: 'emergency', score: 92, temp: 89.4, delta: 34.4, message: 'Immediate shutdown recommended. Fire risk.', acknowledged: false, resolved: false, time: '2025-01-15T10:30:00Z' },
    { id: 'a2', equipment: 'Bearing B7', equipmentId: 'eq-003', severity: 'critical', score: 68, temp: 58.3, delta: 20.3, message: 'Schedule maintenance within 48 hours.', acknowledged: false, resolved: false, time: '2025-01-15T10:15:00Z' },
    { id: 'a3', equipment: 'Transformer T1', equipmentId: 'eq-002', severity: 'warning', score: 42, temp: 72.1, delta: 17.1, message: 'Schedule inspection within 1-2 weeks.', acknowledged: true, resolved: false, time: '2025-01-15T09:45:00Z' },
    { id: 'a4', equipment: 'Breaker CB4', equipmentId: 'eq-008', severity: 'warning', score: 38, temp: 45.8, delta: 10.8, message: 'Monitor temperature trend closely.', acknowledged: true, resolved: false, time: '2025-01-15T08:30:00Z' },
    { id: 'a5', equipment: 'Motor A1', equipmentId: 'eq-001', severity: 'warning', score: 35, temp: 48.2, delta: 3.2, message: 'Minor elevation detected. Continue monitoring.', acknowledged: true, resolved: true, time: '2025-01-14T22:00:00Z' },
];

export default function Alerts() {
    const [alerts, setAlerts] = useState(mockAlerts);
    const [filter, setFilter] = useState('all');
    useAlertWebSocket();

    const filtered = alerts.filter(a => {
        if (filter === 'all') return true;
        if (filter === 'unacknowledged') return !a.acknowledged;
        if (filter === 'active') return !a.resolved;
        return a.severity === filter;
    });

    const unackCount = alerts.filter(a => !a.acknowledged).length;

    const handleAck = (id: string) => {
        setAlerts(prev => prev.map(a => a.id === id ? { ...a, acknowledged: true } : a));
    };

    const handleResolve = (id: string) => {
        setAlerts(prev => prev.map(a => a.id === id ? { ...a, resolved: true } : a));
    };

    return (
        <div className="alerts-page animate-fade-in">
            {/* ── Header ────────────────────────────────────────────────── */}
            <div className="alerts-header">
                <div className="alerts-header__stats">
                    <div className="alerts-stat alerts-stat--emergency">
                        <Zap size={16} />
                        <span>{alerts.filter(a => a.severity === 'emergency' && !a.resolved).length}</span>
                        <span>Emergency</span>
                    </div>
                    <div className="alerts-stat alerts-stat--critical">
                        <AlertTriangle size={16} />
                        <span>{alerts.filter(a => a.severity === 'critical' && !a.resolved).length}</span>
                        <span>Critical</span>
                    </div>
                    <div className="alerts-stat alerts-stat--warning">
                        <Bell size={16} />
                        <span>{alerts.filter(a => a.severity === 'warning' && !a.resolved).length}</span>
                        <span>Warning</span>
                    </div>
                    <div className="alerts-stat alerts-stat--unack">
                        <Shield size={16} />
                        <span>{unackCount}</span>
                        <span>Unacknowledged</span>
                    </div>
                </div>
                <div className="alerts-header__filters">
                    {['all', 'unacknowledged', 'active', 'emergency', 'critical', 'warning'].map(f => (
                        <button
                            key={f}
                            className={`btn btn-secondary filter-btn ${filter === f ? 'filter-btn--active' : ''}`}
                            onClick={() => setFilter(f)}
                        >
                            {f.charAt(0).toUpperCase() + f.slice(1)}
                        </button>
                    ))}
                </div>
            </div>

            {/* ── Alert list ────────────────────────────────────────────── */}
            <div className="alerts-list">
                {filtered.map(alert => (
                    <div key={alert.id} className={`alert-card card alert-card--${alert.severity} ${alert.resolved ? 'alert-card--resolved' : ''}`}>
                        <div className="alert-card__left">
                            <div className={`alert-card__severity-bar severity-bar--${alert.severity}`} />
                            <div className="alert-card__icon">
                                {alert.severity === 'emergency' ? <Zap size={20} /> :
                                    alert.severity === 'critical' ? <AlertTriangle size={20} /> :
                                        <Bell size={20} />}
                            </div>
                        </div>

                        <div className="alert-card__body">
                            <div className="alert-card__top">
                                <h3 className="alert-card__equipment">{alert.equipment}</h3>
                                <span className={`badge badge-${alert.severity}`}>{alert.severity}</span>
                                <span className="alert-card__score">Score: {alert.score}/100</span>
                            </div>
                            <p className="alert-card__message">{alert.message}</p>
                            <div className="alert-card__details">
                                <span>🌡️ {alert.temp.toFixed(1)}°C</span>
                                <span>ΔT: {alert.delta >= 0 ? '+' : ''}{alert.delta.toFixed(1)}°C</span>
                                <span><Clock size={12} /> {new Date(alert.time).toLocaleString()}</span>
                            </div>
                        </div>

                        <div className="alert-card__actions">
                            {!alert.acknowledged && (
                                <button className="btn btn-secondary" onClick={() => handleAck(alert.id)} title="Acknowledge">
                                    <Check size={16} /> Ack
                                </button>
                            )}
                            {alert.acknowledged && !alert.resolved && (
                                <button className="btn btn-primary" onClick={() => handleResolve(alert.id)} title="Resolve">
                                    <CheckCircle2 size={16} /> Resolve
                                </button>
                            )}
                            {alert.resolved && (
                                <span className="alert-card__resolved-badge">
                                    <CheckCircle2 size={14} /> Resolved
                                </span>
                            )}
                        </div>
                    </div>
                ))}

                {filtered.length === 0 && (
                    <div className="empty-state card">
                        <CheckCircle2 size={48} />
                        <p>No alerts matching filter</p>
                    </div>
                )}
            </div>
        </div>
    );
}
