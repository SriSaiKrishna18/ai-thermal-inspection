/**
 * Equipment page — table view with search, filtering, and detail modal.
 */
import { useState } from 'react';
import {
    Server, Search, Plus, MapPin,
    Thermometer, Activity, Edit, MoreHorizontal
} from 'lucide-react';
import './Equipment.css';

const mockEquipment = [
    { id: 'eq-001', name: 'Motor A1', type: 'motor', location: 'Building 3, Floor 2', status: 'active', temp: 48.2, baseline: 45.0, lastInspection: '2h ago', severity: 'normal' },
    { id: 'eq-002', name: 'Transformer T1', type: 'transformer', location: 'Substation A', status: 'active', temp: 72.1, baseline: 55.0, lastInspection: '4h ago', severity: 'warning' },
    { id: 'eq-003', name: 'Bearing B7', type: 'bearing', location: 'Assembly Line 2', status: 'active', temp: 58.3, baseline: 38.0, lastInspection: '1h ago', severity: 'critical' },
    { id: 'eq-004', name: 'Panel C1', type: 'electrical_panel', location: 'Control Room', status: 'maintenance', temp: 32.1, baseline: 30.0, lastInspection: '6h ago', severity: 'normal' },
    { id: 'eq-005', name: 'Pump P3', type: 'pump', location: 'Cooling Tower', status: 'active', temp: 52.7, baseline: 50.0, lastInspection: '30m ago', severity: 'normal' },
    { id: 'eq-006', name: 'Compressor K2', type: 'compressor', location: 'Building 1', status: 'active', temp: 89.4, baseline: 55.0, lastInspection: '15m ago', severity: 'emergency' },
    { id: 'eq-007', name: 'Server Rack S1', type: 'server_rack', location: 'Data Center', status: 'active', temp: 28.5, baseline: 25.0, lastInspection: '3h ago', severity: 'normal' },
    { id: 'eq-008', name: 'Breaker CB4', type: 'circuit_breaker', location: 'Building 2', status: 'active', temp: 45.8, baseline: 35.0, lastInspection: '5h ago', severity: 'warning' },
];

const statusColors: Record<string, string> = {
    active: 'var(--color-normal)', maintenance: 'var(--color-warning)', offline: 'var(--text-muted)',
};

export default function Equipment() {
    const [search, setSearch] = useState('');
    const [filter, setFilter] = useState('all');
    const [selected, setSelected] = useState<string | null>(null);

    const filtered = mockEquipment.filter(eq => {
        const matchSearch = eq.name.toLowerCase().includes(search.toLowerCase())
            || eq.location.toLowerCase().includes(search.toLowerCase());
        const matchFilter = filter === 'all' || eq.severity === filter;
        return matchSearch && matchFilter;
    });

    const selectedItem = mockEquipment.find(e => e.id === selected);

    return (
        <div className="equipment-page animate-fade-in">
            {/* ── Header ────────────────────────────────────────────────── */}
            <div className="page-header">
                <div className="page-header__search">
                    <Search size={16} />
                    <input
                        type="text"
                        placeholder="Search equipment..."
                        className="input"
                        value={search}
                        onChange={e => setSearch(e.target.value)}
                    />
                </div>
                <div className="page-header__filters">
                    {['all', 'normal', 'warning', 'critical', 'emergency'].map(f => (
                        <button
                            key={f}
                            className={`btn btn-secondary filter-btn ${filter === f ? 'filter-btn--active' : ''}`}
                            onClick={() => setFilter(f)}
                        >
                            {f === 'all' ? 'All' : f.charAt(0).toUpperCase() + f.slice(1)}
                        </button>
                    ))}
                </div>
                <button className="btn btn-primary">
                    <Plus size={16} /> Add Equipment
                </button>
            </div>

            {/* ── Table ─────────────────────────────────────────────────── */}
            <div className="card table-card">
                <table className="data-table">
                    <thead>
                        <tr>
                            <th>Equipment</th>
                            <th>Type</th>
                            <th>Location</th>
                            <th>Status</th>
                            <th>Current Temp</th>
                            <th>ΔT</th>
                            <th>Severity</th>
                            <th>Last Inspection</th>
                            <th></th>
                        </tr>
                    </thead>
                    <tbody>
                        {filtered.map(eq => {
                            const delta = eq.temp - eq.baseline;
                            return (
                                <tr key={eq.id} onClick={() => setSelected(eq.id)} style={{ cursor: 'pointer' }}>
                                    <td>
                                        <div className="eq-name">
                                            <Server size={16} />
                                            <span>{eq.name}</span>
                                        </div>
                                    </td>
                                    <td><span className="eq-type">{eq.type.replace('_', ' ')}</span></td>
                                    <td>
                                        <span className="eq-location"><MapPin size={12} /> {eq.location}</span>
                                    </td>
                                    <td>
                                        <span className="eq-status" style={{ color: statusColors[eq.status] }}>
                                            <Activity size={12} /> {eq.status}
                                        </span>
                                    </td>
                                    <td className="eq-temp">
                                        <Thermometer size={14} /> {eq.temp.toFixed(1)}°C
                                    </td>
                                    <td>
                                        <span className={`eq-delta ${delta > 20 ? 'eq-delta--hot' : delta > 10 ? 'eq-delta--warm' : ''}`}>
                                            {delta >= 0 ? '+' : ''}{delta.toFixed(1)}°C
                                        </span>
                                    </td>
                                    <td><span className={`badge badge-${eq.severity}`}>{eq.severity}</span></td>
                                    <td className="eq-time">{eq.lastInspection}</td>
                                    <td>
                                        <button className="btn btn-secondary" style={{ padding: '6px 8px' }} onClick={e => e.stopPropagation()}>
                                            <MoreHorizontal size={14} />
                                        </button>
                                    </td>
                                </tr>
                            );
                        })}
                    </tbody>
                </table>
                {filtered.length === 0 && (
                    <div className="empty-state">
                        <Server size={40} />
                        <p>No equipment found matching your criteria</p>
                    </div>
                )}
            </div>

            {/* ── Detail Drawer ─────────────────────────────────────────── */}
            {selectedItem && (
                <div className="detail-drawer animate-slide-in">
                    <div className="detail-drawer__overlay" onClick={() => setSelected(null)} />
                    <div className="detail-drawer__panel card">
                        <div className="detail-drawer__header">
                            <h2>{selectedItem.name}</h2>
                            <button className="btn btn-secondary" onClick={() => setSelected(null)}>✕</button>
                        </div>
                        <div className="detail-drawer__content">
                            <div className="detail-stats">
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Current Temperature</span>
                                    <span className="detail-stat__value">{selectedItem.temp.toFixed(1)}°C</span>
                                </div>
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Baseline</span>
                                    <span className="detail-stat__value">{selectedItem.baseline.toFixed(1)}°C</span>
                                </div>
                                <div className="detail-stat">
                                    <span className="detail-stat__label">ΔT from Baseline</span>
                                    <span className="detail-stat__value">{(selectedItem.temp - selectedItem.baseline).toFixed(1)}°C</span>
                                </div>
                                <div className="detail-stat">
                                    <span className="detail-stat__label">Severity</span>
                                    <span className={`badge badge-${selectedItem.severity}`}>{selectedItem.severity}</span>
                                </div>
                            </div>
                            <div className="detail-info">
                                <p><strong>Type:</strong> {selectedItem.type.replace('_', ' ')}</p>
                                <p><strong>Location:</strong> {selectedItem.location}</p>
                                <p><strong>Status:</strong> {selectedItem.status}</p>
                                <p><strong>Last Inspection:</strong> {selectedItem.lastInspection}</p>
                            </div>
                            <div className="detail-actions">
                                <button className="btn btn-primary"><Thermometer size={16} /> Run Inspection</button>
                                <button className="btn btn-secondary"><Edit size={16} /> Edit</button>
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
