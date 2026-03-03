/**
 * Inspections page — inspection history with thermal viewer and report download.
 */
import { useState } from 'react';
import {
    Download, Eye, Clock, Thermometer,
    Camera, Upload, CheckCircle2, AlertTriangle, XCircle
} from 'lucide-react';
import {
    BarChart, Bar, XAxis, Tooltip,
    ResponsiveContainer
} from 'recharts';
import './Inspections.css';

const mockInspections = [
    { id: 'insp-001', equipment: 'Compressor K2', equipmentId: 'eq-006', status: 'completed', severity: 'emergency', maxTemp: 89.4, meanTemp: 65.2, anomalies: 3, date: '2025-01-15T10:30:00Z', hasReport: true },
    { id: 'insp-002', equipment: 'Bearing B7', equipmentId: 'eq-003', status: 'completed', severity: 'critical', maxTemp: 58.3, meanTemp: 42.1, anomalies: 2, date: '2025-01-15T09:15:00Z', hasReport: true },
    { id: 'insp-003', equipment: 'Transformer T1', equipmentId: 'eq-002', status: 'completed', severity: 'warning', maxTemp: 72.1, meanTemp: 58.8, anomalies: 1, date: '2025-01-15T08:00:00Z', hasReport: true },
    { id: 'insp-004', equipment: 'Motor A1', equipmentId: 'eq-001', status: 'completed', severity: 'normal', maxTemp: 48.2, meanTemp: 44.5, anomalies: 0, date: '2025-01-14T16:00:00Z', hasReport: true },
    { id: 'insp-005', equipment: 'Pump P3', equipmentId: 'eq-005', status: 'processing', severity: null, maxTemp: null, meanTemp: null, anomalies: null, date: '2025-01-15T10:45:00Z', hasReport: false },
    { id: 'insp-006', equipment: 'Panel C1', equipmentId: 'eq-004', status: 'completed', severity: 'normal', maxTemp: 32.1, meanTemp: 29.8, anomalies: 0, date: '2025-01-14T14:00:00Z', hasReport: true },
];

const mockWeeklyStats = [
    { day: 'Mon', inspections: 12, anomalies: 3 },
    { day: 'Tue', inspections: 15, anomalies: 5 },
    { day: 'Wed', inspections: 9, anomalies: 2 },
    { day: 'Thu', inspections: 18, anomalies: 6 },
    { day: 'Fri', inspections: 22, anomalies: 4 },
    { day: 'Sat', inspections: 5, anomalies: 1 },
    { day: 'Sun', inspections: 3, anomalies: 0 },
];

const statusIcons: Record<string, React.ReactNode> = {
    completed: <CheckCircle2 size={14} />,
    processing: <Clock size={14} />,
    failed: <XCircle size={14} />,
};
const statusColors: Record<string, string> = {
    completed: 'var(--color-normal)',
    processing: 'var(--color-warning)',
    failed: 'var(--color-emergency)',
};

export default function Inspections() {
    const [selected, setSelected] = useState<string | null>(null);
    const selectedInsp = mockInspections.find(i => i.id === selected);

    return (
        <div className="inspections-page animate-fade-in">
            {/* ── Stats bar ─────────────────────────────────────────────── */}
            <div className="insp-stats">
                <div className="card insp-stat-card">
                    <Camera size={20} className="insp-stat-icon" />
                    <div>
                        <span className="insp-stat-value">{mockInspections.length}</span>
                        <span className="insp-stat-label">Total Inspections</span>
                    </div>
                </div>
                <div className="card insp-stat-card">
                    <AlertTriangle size={20} className="insp-stat-icon" style={{ color: 'var(--color-critical)' }} />
                    <div>
                        <span className="insp-stat-value">{mockInspections.filter(i => i.anomalies && i.anomalies > 0).length}</span>
                        <span className="insp-stat-label">With Anomalies</span>
                    </div>
                </div>
                <div className="card insp-stat-card" style={{ gridColumn: 'span 2' }}>
                    <div style={{ width: '100%' }}>
                        <h4 style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 8 }}>Weekly Activity</h4>
                        <ResponsiveContainer width="100%" height={80}>
                            <BarChart data={mockWeeklyStats}>
                                <Bar dataKey="inspections" fill="var(--accent)" radius={[3, 3, 0, 0]} />
                                <Bar dataKey="anomalies" fill="var(--color-critical)" radius={[3, 3, 0, 0]} />
                                <XAxis dataKey="day" stroke="var(--text-muted)" fontSize={10} tickLine={false} axisLine={false} />
                                <Tooltip
                                    contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 6, fontSize: 12 }}
                                />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>

            {/* ── Upload area ───────────────────────────────────────────── */}
            <div className="card upload-zone">
                <Upload size={24} />
                <div>
                    <h3>Upload Thermal Image</h3>
                    <p>Drag & drop a FLIR radiometric image or click to browse</p>
                </div>
                <button className="btn btn-primary"><Camera size={16} /> Upload Image</button>
            </div>

            {/* ── Table ─────────────────────────────────────────────────── */}
            <div className="card table-card">
                <table className="data-table">
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Equipment</th>
                            <th>Status</th>
                            <th>Severity</th>
                            <th>Max Temp</th>
                            <th>Anomalies</th>
                            <th>Date</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        {mockInspections.map(insp => (
                            <tr key={insp.id}>
                                <td className="insp-id">{insp.id}</td>
                                <td className="insp-eq">{insp.equipment}</td>
                                <td>
                                    <span className="insp-status" style={{ color: statusColors[insp.status] }}>
                                        {statusIcons[insp.status]} {insp.status}
                                    </span>
                                </td>
                                <td>
                                    {insp.severity ?
                                        <span className={`badge badge-${insp.severity}`}>{insp.severity}</span> :
                                        <span className="insp-pending">Pending...</span>
                                    }
                                </td>
                                <td className="insp-temp">
                                    {insp.maxTemp !== null ? `${insp.maxTemp.toFixed(1)}°C` : '—'}
                                </td>
                                <td>
                                    {insp.anomalies !== null ? (
                                        <span className={insp.anomalies > 0 ? 'insp-anomaly-count' : ''}>
                                            {insp.anomalies}
                                        </span>
                                    ) : '—'}
                                </td>
                                <td className="insp-date">{new Date(insp.date).toLocaleString()}</td>
                                <td>
                                    <div className="insp-actions">
                                        <button className="btn btn-secondary" style={{ padding: '5px 8px' }} onClick={() => setSelected(insp.id)}>
                                            <Eye size={14} />
                                        </button>
                                        {insp.hasReport && (
                                            <button className="btn btn-secondary" style={{ padding: '5px 8px' }}>
                                                <Download size={14} />
                                            </button>
                                        )}
                                    </div>
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            {/* ── Detail Modal ──────────────────────────────────────────── */}
            {selectedInsp && (
                <div className="detail-drawer animate-slide-in">
                    <div className="detail-drawer__overlay" onClick={() => setSelected(null)} />
                    <div className="detail-drawer__panel card">
                        <div className="detail-drawer__header">
                            <h2>Inspection: {selectedInsp.equipment}</h2>
                            <button className="btn btn-secondary" onClick={() => setSelected(null)}>✕</button>
                        </div>
                        <div className="detail-drawer__content">
                            <div className="insp-detail-grid">
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Status</span>
                                    <span className="detail-stat__value" style={{ color: statusColors[selectedInsp.status], fontSize: 16 }}>
                                        {statusIcons[selectedInsp.status]} {selectedInsp.status}
                                    </span>
                                </div>
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Severity</span>
                                    {selectedInsp.severity ?
                                        <span className={`badge badge-${selectedInsp.severity}`}>{selectedInsp.severity}</span> :
                                        <span>Pending</span>
                                    }
                                </div>
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Max Temperature</span>
                                    <span className="detail-stat__value">{selectedInsp.maxTemp?.toFixed(1) ?? '—'}°C</span>
                                </div>
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Anomalies Found</span>
                                    <span className="detail-stat__value">{selectedInsp.anomalies ?? '—'}</span>
                                </div>
                            </div>

                            {/* Thermal viewer placeholder */}
                            <div className="thermal-viewer">
                                <div className="thermal-viewer__canvas">
                                    <Thermometer size={40} />
                                    <p>Thermal image viewer</p>
                                    <span>Anomaly overlay and region highlighting</span>
                                </div>
                            </div>

                            <div className="detail-actions">
                                <button className="btn btn-primary"><Download size={16} /> Download Report</button>
                                <button className="btn btn-secondary"><Eye size={16} /> Full Screen</button>
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
