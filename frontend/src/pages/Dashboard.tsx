/**
 * Dashboard — Main overview page with KPI cards, severity chart,
 * thermal heatmap, recent alerts, and system status.
 */
import { useState } from 'react';
import {
    AreaChart, Area, XAxis, YAxis, CartesianGrid,
    Tooltip, ResponsiveContainer, PieChart, Pie, Cell, Legend,
} from 'recharts';
import {
    Thermometer, AlertTriangle, Server, TrendingUp,
    Activity, Zap, Clock,
} from 'lucide-react';
import { useAlertWebSocket } from '../hooks/useAlertWebSocket';
import './Dashboard.css';

// ── Mock data (replaced by real API calls once backend is running) ─────
const mockTempTrend = Array.from({ length: 48 }, (_, i) => ({
    time: `${String(i * 0.5).padStart(2)}:00`,
    motor: 45 + Math.sin(i / 6) * 5 + Math.random() * 2,
    transformer: 55 + Math.sin(i / 8) * 4 + Math.random() * 1.5,
    bearing: 38 + Math.sin(i / 4) * 3 + Math.random() * 3,
}));

const mockSeverity = [
    { name: 'Normal', value: 42, color: 'hsl(160, 84%, 39%)' },
    { name: 'Warning', value: 8, color: 'hsl(38, 92%, 50%)' },
    { name: 'Critical', value: 3, color: 'hsl(24, 94%, 50%)' },
    { name: 'Emergency', value: 1, color: 'hsl(0, 84%, 60%)' },
];

const mockRecentAlerts = [
    { id: 1, equipment: 'Motor A3', severity: 'critical', temp: 82.4, delta: 27.4, time: '5 min ago' },
    { id: 2, equipment: 'Bearing B7', severity: 'warning', temp: 58.2, delta: 13.2, time: '12 min ago' },
    { id: 3, equipment: 'Panel C1', severity: 'emergency', temp: 112.8, delta: 52.8, time: '1 hr ago' },
    { id: 4, equipment: 'Transformer T2', severity: 'warning', temp: 71.5, delta: 16.5, time: '2 hr ago' },
];

const mockHeatmap = Array.from({ length: 8 }, (_, row) =>
    Array.from({ length: 12 }, (_, col) => {
        const base = 35 + Math.random() * 20;
        const hotspot = (row === 3 && col === 7) || (row === 5 && col === 2);
        return hotspot ? base + 40 + Math.random() * 15 : base;
    })
);

export default function Dashboard() {
    const { connected } = useAlertWebSocket();
    const [systemStatus] = useState({
        equipment: 54, inspections: 1247, alerts: 12, uptime: '99.7%',
    });

    return (
        <div className="dashboard animate-fade-in">
            {/* ── KPI Cards ─────────────────────────────────────────────── */}
            <div className="kpi-grid">
                <KpiCard
                    icon={<Server size={20} />}
                    label="Monitored Equipment"
                    value={systemStatus.equipment}
                    trend="+3 this week"
                    color="var(--accent)"
                />
                <KpiCard
                    icon={<Thermometer size={20} />}
                    label="Total Inspections"
                    value={systemStatus.inspections.toLocaleString()}
                    trend="+48 today"
                    color="var(--color-normal)"
                />
                <KpiCard
                    icon={<AlertTriangle size={20} />}
                    label="Active Alerts"
                    value={systemStatus.alerts}
                    trend="4 unacknowledged"
                    color="var(--color-warning)"
                    pulse={systemStatus.alerts > 0}
                />
                <KpiCard
                    icon={<Activity size={20} />}
                    label="System Uptime"
                    value={systemStatus.uptime}
                    trend="Last 30 days"
                    color="var(--color-normal)"
                />
            </div>

            {/* ── Charts Row ────────────────────────────────────────────── */}
            <div className="charts-row">
                {/* Temperature Trend */}
                <div className="card chart-card">
                    <div className="chart-card__header">
                        <h3><TrendingUp size={16} /> Temperature Trends (24h)</h3>
                    </div>
                    <ResponsiveContainer width="100%" height={280}>
                        <AreaChart data={mockTempTrend}>
                            <defs>
                                <linearGradient id="gradMotor" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="0%" stopColor="hsl(0, 84%, 60%)" stopOpacity={0.3} />
                                    <stop offset="100%" stopColor="hsl(0, 84%, 60%)" stopOpacity={0} />
                                </linearGradient>
                                <linearGradient id="gradTransformer" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="0%" stopColor="hsl(38, 92%, 50%)" stopOpacity={0.3} />
                                    <stop offset="100%" stopColor="hsl(38, 92%, 50%)" stopOpacity={0} />
                                </linearGradient>
                                <linearGradient id="gradBearing" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="0%" stopColor="hsl(217, 91%, 60%)" stopOpacity={0.3} />
                                    <stop offset="100%" stopColor="hsl(217, 91%, 60%)" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <CartesianGrid strokeDasharray="3 3" stroke="hsl(222,20%,20%)" />
                            <XAxis dataKey="time" stroke="hsl(215,10%,45%)" fontSize={11} tickLine={false} />
                            <YAxis stroke="hsl(215,10%,45%)" fontSize={11} tickLine={false} unit="°C" />
                            <Tooltip
                                contentStyle={{ background: 'hsl(222,35%,12%)', border: '1px solid hsl(222,20%,25%)', borderRadius: 8, fontSize: 13 }}
                                labelStyle={{ color: 'hsl(215,15%,65%)' }}
                            />
                            <Area type="monotone" dataKey="motor" stroke="hsl(0, 84%, 60%)" fill="url(#gradMotor)" strokeWidth={2} name="Motor" />
                            <Area type="monotone" dataKey="transformer" stroke="hsl(38, 92%, 50%)" fill="url(#gradTransformer)" strokeWidth={2} name="Transformer" />
                            <Area type="monotone" dataKey="bearing" stroke="hsl(217, 91%, 60%)" fill="url(#gradBearing)" strokeWidth={2} name="Bearing" />
                            <Legend wrapperStyle={{ fontSize: 12, paddingTop: 10 }} />
                        </AreaChart>
                    </ResponsiveContainer>
                </div>

                {/* Severity Distribution */}
                <div className="card chart-card chart-card--small">
                    <div className="chart-card__header">
                        <h3><Zap size={16} /> Severity Distribution</h3>
                    </div>
                    <ResponsiveContainer width="100%" height={280}>
                        <PieChart>
                            <Pie
                                data={mockSeverity}
                                cx="50%" cy="50%"
                                innerRadius={60} outerRadius={95}
                                paddingAngle={4}
                                dataKey="value"
                            >
                                {mockSeverity.map((entry, idx) => (
                                    <Cell key={idx} fill={entry.color} stroke="transparent" />
                                ))}
                            </Pie>
                            <Tooltip contentStyle={{ background: 'hsl(222,35%,12%)', border: '1px solid hsl(222,20%,25%)', borderRadius: 8 }} />
                            <Legend wrapperStyle={{ fontSize: 12 }} />
                        </PieChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* ── Bottom Row ────────────────────────────────────────────── */}
            <div className="bottom-row">
                {/* Thermal Heatmap */}
                <div className="card">
                    <div className="chart-card__header">
                        <h3><Thermometer size={16} /> Facility Thermal Map</h3>
                    </div>
                    <div className="heatmap">
                        {mockHeatmap.map((row, ri) => (
                            <div className="heatmap__row" key={ri}>
                                {row.map((temp, ci) => (
                                    <div
                                        key={ci}
                                        className="heatmap__cell"
                                        style={{ background: tempToColor(temp) }}
                                        title={`${temp.toFixed(1)}°C`}
                                    >
                                        {temp > 70 && <span className="heatmap__value">{temp.toFixed(0)}</span>}
                                    </div>
                                ))}
                            </div>
                        ))}
                        <div className="heatmap__legend">
                            <span>30°C</span>
                            <div className="heatmap__gradient" />
                            <span>100°C</span>
                        </div>
                    </div>
                </div>

                {/* Recent Alerts */}
                <div className="card">
                    <div className="chart-card__header">
                        <h3><Bell size={16} /> Recent Alerts</h3>
                        <div className="connection-status">
                            <span className={`status-dot ${connected ? 'status-dot--online' : 'status-dot--offline'}`} />
                            {connected ? 'Live' : 'Offline'}
                        </div>
                    </div>
                    <div className="alert-feed">
                        {mockRecentAlerts.map(alert => (
                            <div key={alert.id} className={`alert-feed__item alert-feed__item--${alert.severity}`}>
                                <div className="alert-feed__icon">
                                    <AlertTriangle size={16} />
                                </div>
                                <div className="alert-feed__content">
                                    <div className="alert-feed__top">
                                        <span className="alert-feed__name">{alert.equipment}</span>
                                        <span className={`badge badge-${alert.severity}`}>{alert.severity}</span>
                                    </div>
                                    <div className="alert-feed__stats">
                                        <span>{alert.temp.toFixed(1)}°C</span>
                                        <span>ΔT: {alert.delta.toFixed(1)}°C</span>
                                    </div>
                                </div>
                                <span className="alert-feed__time"><Clock size={12} /> {alert.time}</span>
                            </div>
                        ))}
                    </div>
                </div>
            </div>
        </div>
    );
}

// ── Components ───────────────────────────────────────────────────────────

function KpiCard({ icon, label, value, trend, color, pulse }: {
    icon: React.ReactNode; label: string; value: string | number;
    trend: string; color: string; pulse?: boolean;
}) {
    return (
        <div className={`card kpi-card ${pulse ? 'kpi-card--pulse' : ''}`}>
            <div className="kpi-card__icon" style={{ background: `${color}15`, color }}>{icon}</div>
            <div className="kpi-card__data">
                <span className="kpi-card__value">{value}</span>
                <span className="kpi-card__label">{label}</span>
            </div>
            <span className="kpi-card__trend">{trend}</span>
        </div>
    );
}

function Bell({ size }: { size: number }) {
    return <AlertTriangle size={size} />;
}

// ── Utils ────────────────────────────────────────────────────────────────

function tempToColor(temp: number): string {
    const t = Math.min(Math.max((temp - 30) / 70, 0), 1); // normalize 30-100°C
    if (t < 0.33) {
        const f = t / 0.33;
        return `hsl(${220 - f * 40}, ${70 + f * 10}%, ${45 + f * 10}%)`;
    } else if (t < 0.66) {
        const f = (t - 0.33) / 0.33;
        return `hsl(${180 - f * 140}, ${80 + f * 12}%, ${50 + f * 5}%)`;
    } else {
        const f = (t - 0.66) / 0.34;
        return `hsl(${40 - f * 40}, ${92}%, ${55 - f * 10}%)`;
    }
}
