/**
 * Settings page — system configuration and user preferences.
 */
import { useState } from 'react';
import {
    Settings as SettingsIcon, Bell, Database,
    Save, Server, Wifi
} from 'lucide-react';
import './Settings.css';

export default function Settings() {
    const [notifications, setNotifications] = useState({
        slack: true, email: false, websocket: true, emergencyOnly: false,
    });
    const [inference, setInference] = useState({
        confidence: 0.45, device: 'cpu', autoAnalyze: true,
    });


    return (
        <div className="settings-page animate-fade-in">
            {/* ── Notification Settings ─────────────────────────────────── */}
            <section className="card settings-section">
                <div className="settings-section__header">
                    <Bell size={18} />
                    <h2>Notification Settings</h2>
                </div>
                <div className="settings-grid">
                    <ToggleRow
                        label="Slack Notifications"
                        desc="Send alerts to configured Slack channel"
                        checked={notifications.slack}
                        onChange={v => setNotifications(p => ({ ...p, slack: v }))}
                    />
                    <ToggleRow
                        label="Email Notifications"
                        desc="Send email alerts to registered addresses"
                        checked={notifications.email}
                        onChange={v => setNotifications(p => ({ ...p, email: v }))}
                    />
                    <ToggleRow
                        label="WebSocket Live Feed"
                        desc="Stream real-time alerts to dashboard"
                        checked={notifications.websocket}
                        onChange={v => setNotifications(p => ({ ...p, websocket: v }))}
                    />
                    <ToggleRow
                        label="Emergency Only"
                        desc="Suppress non-emergency notifications"
                        checked={notifications.emergencyOnly}
                        onChange={v => setNotifications(p => ({ ...p, emergencyOnly: v }))}
                    />
                </div>
            </section>

            {/* ── Inference Settings ────────────────────────────────────── */}
            <section className="card settings-section">
                <div className="settings-section__header">
                    <Server size={18} />
                    <h2>AI Inference Settings</h2>
                </div>
                <div className="settings-grid">
                    <div className="settings-row">
                        <div className="settings-row__info">
                            <span className="settings-row__label">Confidence Threshold</span>
                            <span className="settings-row__desc">Minimum confidence for detection ({(inference.confidence * 100).toFixed(0)}%)</span>
                        </div>
                        <input
                            type="range"
                            min="0.1" max="0.95" step="0.05"
                            value={inference.confidence}
                            onChange={e => setInference(p => ({ ...p, confidence: parseFloat(e.target.value) }))}
                            className="settings-slider"
                        />
                    </div>
                    <div className="settings-row">
                        <div className="settings-row__info">
                            <span className="settings-row__label">Inference Device</span>
                            <span className="settings-row__desc">Hardware for model inference</span>
                        </div>
                        <select
                            className="input settings-select"
                            value={inference.device}
                            onChange={e => setInference(p => ({ ...p, device: e.target.value }))}
                        >
                            <option value="cpu">CPU</option>
                            <option value="cuda">CUDA (GPU)</option>
                            <option value="tensorrt">TensorRT</option>
                        </select>
                    </div>
                    <ToggleRow
                        label="Auto-Analyze on Upload"
                        desc="Automatically run inference pipeline when images are uploaded"
                        checked={inference.autoAnalyze}
                        onChange={v => setInference(p => ({ ...p, autoAnalyze: v }))}
                    />
                </div>
            </section>

            {/* ── System Info ───────────────────────────────────────────── */}
            <section className="card settings-section">
                <div className="settings-section__header">
                    <Database size={18} />
                    <h2>System Status</h2>
                </div>
                <div className="system-status-grid">
                    <StatusItem icon={<Database size={16} />} service="PostgreSQL" status="Connected" ok />
                    <StatusItem icon={<Wifi size={16} />} service="Redis" status="Connected" ok />
                    <StatusItem icon={<Server size={16} />} service="MinIO" status="Connected" ok />
                    <StatusItem icon={<SettingsIcon size={16} />} service="Celery Workers" status="3 active" ok />
                </div>
            </section>

            <button className="btn btn-primary save-btn">
                <Save size={16} /> Save Settings
            </button>
        </div>
    );
}

function ToggleRow({ label, desc, checked, onChange }: {
    label: string; desc: string; checked: boolean; onChange: (v: boolean) => void;
}) {
    return (
        <div className="settings-row">
            <div className="settings-row__info">
                <span className="settings-row__label">{label}</span>
                <span className="settings-row__desc">{desc}</span>
            </div>
            <button
                className={`toggle ${checked ? 'toggle--on' : ''}`}
                onClick={() => onChange(!checked)}
                role="switch"
                aria-checked={checked}
            >
                <span className="toggle__knob" />
            </button>
        </div>
    );
}

function StatusItem({ icon, service, status, ok }: {
    icon: React.ReactNode; service: string; status: string; ok: boolean;
}) {
    return (
        <div className="system-status-item">
            {icon}
            <span className="system-status-service">{service}</span>
            <span className={`system-status-value ${ok ? 'system-status-value--ok' : 'system-status-value--err'}`}>
                {status}
            </span>
        </div>
    );
}
