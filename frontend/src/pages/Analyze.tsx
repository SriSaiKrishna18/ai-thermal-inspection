/**
 * Analyze.tsx — Thermal image analysis page.
 *
 * Drag-and-drop or click to upload a thermal image.
 * Calls /analyze endpoint and displays real-time results:
 *   - Detection results (objects found)
 *   - Anomaly segmentation summary
 *   - Severity classification with visual badge
 *   - Image processing metrics
 */
import { useState, useCallback, useRef } from 'react';
import {
    Upload, Zap, ThermometerSun, AlertTriangle, CheckCircle,
    Clock, BarChart3, Eye, Layers, Activity, ImageIcon
} from 'lucide-react';
import './Analyze.css';

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

interface AnalysisResult {
    status: string;
    filename: string;
    image_shape: number[];
    results: {
        detections: Array<{
            bbox: number[];
            class: string;
            confidence: number;
            class_id: number;
        }>;
        anomaly_regions: Array<{
            label: number;
            area: number;
            centroid: [number, number];
            circularity: number;
        }>;
        overall_severity: string;
        severity_score: number;
        recommended_action: string;
        max_temperature: number;
        mean_temperature: number;
        delta_from_baseline: number;
        ip_metrics: Record<string, number | boolean | string>;
        explanation_text: string;
        inference_time_ms: number;
        anomaly_pixel_count?: number;
        anomaly_area_ratio?: number;
    };
}

const SEVERITY_CONFIG: Record<string, { color: string; icon: typeof CheckCircle; label: string }> = {
    normal: { color: 'normal', icon: CheckCircle, label: 'Normal' },
    warning: { color: 'warning', icon: AlertTriangle, label: 'Warning' },
    critical: { color: 'critical', icon: AlertTriangle, label: 'Critical' },
    emergency: { color: 'emergency', icon: Zap, label: 'Emergency' },
};

export default function Analyze() {
    const [file, setFile] = useState<File | null>(null);
    const [preview, setPreview] = useState<string | null>(null);
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState<AnalysisResult | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [dragOver, setDragOver] = useState(false);
    const [baselineTemp, setBaselineTemp] = useState<string>('');
    const inputRef = useRef<HTMLInputElement>(null);

    const handleFile = useCallback((f: File) => {
        setFile(f);
        setError(null);
        setResult(null);
        const reader = new FileReader();
        reader.onload = () => setPreview(reader.result as string);
        reader.readAsDataURL(f);
    }, []);

    const handleDrop = useCallback((e: React.DragEvent) => {
        e.preventDefault();
        setDragOver(false);
        const f = e.dataTransfer.files[0];
        if (f && f.type.startsWith('image/')) handleFile(f);
    }, [handleFile]);

    const handleUpload = async () => {
        if (!file) return;
        setLoading(true);
        setError(null);

        try {
            const form = new FormData();
            form.append('file', file);
            if (baselineTemp) {
                form.append('baseline_temp', baselineTemp);
            }

            const res = await fetch(`${BASE_URL}/analyze/`, {
                method: 'POST',
                body: form,
            });

            if (!res.ok) {
                const err = await res.json().catch(() => ({ detail: res.statusText }));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }

            const data: AnalysisResult = await res.json();
            setResult(data);
        } catch (err: any) {
            setError(err.message || 'Analysis failed');
        } finally {
            setLoading(false);
        }
    };

    const reset = () => {
        setFile(null);
        setPreview(null);
        setResult(null);
        setError(null);
    };

    const sev = result ? SEVERITY_CONFIG[result.results.overall_severity] || SEVERITY_CONFIG.normal : null;
    const SevIcon = sev?.icon || CheckCircle;

    return (
        <div className="analyze animate-fade-in">
            {/* ── Header ──────────────────────────────────────────────────── */}
            <div className="analyze__header">
                <div>
                    <h2 className="analyze__title">
                        <Eye size={24} /> Thermal Image Analysis
                    </h2>
                    <p className="analyze__subtitle">
                        Upload a thermal image for AI-powered detection, segmentation, and severity scoring
                    </p>
                </div>
                {result && (
                    <button className="btn btn-secondary" onClick={reset}>
                        New Analysis
                    </button>
                )}
            </div>

            <div className="analyze__grid">
                {/* ── Upload Zone ──────────────────────────────────────────── */}
                <div className="analyze__upload-section">
                    <div
                        className={`analyze__dropzone ${dragOver ? 'analyze__dropzone--active' : ''} ${preview ? 'analyze__dropzone--has-image' : ''}`}
                        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                        onDragLeave={() => setDragOver(false)}
                        onDrop={handleDrop}
                        onClick={() => !preview && inputRef.current?.click()}
                    >
                        <input
                            ref={inputRef}
                            type="file"
                            accept="image/*"
                            hidden
                            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
                        />

                        {preview ? (
                            <div className="analyze__preview-wrap">
                                <img src={preview} alt="Thermal preview" className="analyze__preview-img" />
                                <div className="analyze__preview-overlay">
                                    <button className="btn btn-secondary" onClick={(e) => { e.stopPropagation(); reset(); }}>
                                        Change Image
                                    </button>
                                </div>
                            </div>
                        ) : (
                            <div className="analyze__drop-content">
                                <div className="analyze__drop-icon">
                                    <Upload size={32} />
                                </div>
                                <h3>Drop thermal image here</h3>
                                <p>or click to browse • JPEG, PNG, TIFF</p>
                            </div>
                        )}
                    </div>

                    {/* Baseline temp input + Analyze button */}
                    {file && !result && (
                        <div className="analyze__controls animate-fade-in">
                            <div className="analyze__control-row">
                                <div className="analyze__input-group">
                                    <label>Baseline Temperature (°C)</label>
                                    <input
                                        className="input"
                                        type="number"
                                        placeholder="e.g. 25"
                                        value={baselineTemp}
                                        onChange={(e) => setBaselineTemp(e.target.value)}
                                    />
                                </div>
                                <button
                                    className="btn btn-primary analyze__submit-btn"
                                    onClick={handleUpload}
                                    disabled={loading}
                                >
                                    {loading ? (
                                        <>
                                            <span className="analyze__spinner" />
                                            Analyzing...
                                        </>
                                    ) : (
                                        <>
                                            <Zap size={16} />
                                            Analyze Image
                                        </>
                                    )}
                                </button>
                            </div>
                            <p className="analyze__file-info">
                                <ImageIcon size={14} />
                                {file.name} ({(file.size / 1024).toFixed(0)} KB)
                            </p>
                        </div>
                    )}
                </div>

                {/* ── Results ──────────────────────────────────────────────── */}
                {result && (
                    <div className="analyze__results animate-fade-in">
                        {/* Severity Hero Card */}
                        <div className={`analyze__severity-card analyze__severity-card--${sev?.color}`}>
                            <div className="analyze__severity-icon">
                                <SevIcon size={28} />
                            </div>
                            <div className="analyze__severity-info">
                                <span className="analyze__severity-label">
                                    {sev?.label}
                                </span>
                                <span className="analyze__severity-score">
                                    Score: {result.results.severity_score}/100
                                </span>
                            </div>
                            <div className="analyze__severity-bar-wrap">
                                <div
                                    className="analyze__severity-bar"
                                    style={{ width: `${Math.min(result.results.severity_score, 100)}%` }}
                                />
                            </div>
                        </div>

                        {/* Action card */}
                        {result.results.recommended_action && (
                            <div className="card analyze__action-card">
                                <AlertTriangle size={16} />
                                <span>{result.results.recommended_action}</span>
                            </div>
                        )}

                        {/* Temperature stats */}
                        <div className="analyze__stats-grid">
                            <div className="card analyze__stat">
                                <ThermometerSun size={18} className="analyze__stat-icon" />
                                <div>
                                    <span className="analyze__stat-value">
                                        {result.results.max_temperature.toFixed(1)}
                                    </span>
                                    <span className="analyze__stat-label">Max Temp</span>
                                </div>
                            </div>
                            <div className="card analyze__stat">
                                <Activity size={18} className="analyze__stat-icon" />
                                <div>
                                    <span className="analyze__stat-value">
                                        {result.results.mean_temperature.toFixed(1)}
                                    </span>
                                    <span className="analyze__stat-label">Mean Temp</span>
                                </div>
                            </div>
                            <div className="card analyze__stat">
                                <Layers size={18} className="analyze__stat-icon" />
                                <div>
                                    <span className="analyze__stat-value">
                                        {result.results.detections.length}
                                    </span>
                                    <span className="analyze__stat-label">Detections</span>
                                </div>
                            </div>
                            <div className="card analyze__stat">
                                <Clock size={18} className="analyze__stat-icon" />
                                <div>
                                    <span className="analyze__stat-value">
                                        {result.results.inference_time_ms.toFixed(0)}ms
                                    </span>
                                    <span className="analyze__stat-label">Inference</span>
                                </div>
                            </div>
                        </div>

                        {/* Detections table */}
                        {result.results.detections.length > 0 && (
                            <div className="card">
                                <h3 className="analyze__section-title">
                                    <Layers size={16} /> Detected Objects
                                </h3>
                                <table className="data-table">
                                    <thead>
                                        <tr>
                                            <th>Class</th>
                                            <th>Confidence</th>
                                            <th>Bounding Box</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {result.results.detections.map((det, i) => (
                                            <tr key={i}>
                                                <td>
                                                    <span className="badge badge-normal">
                                                        {det.class}
                                                    </span>
                                                </td>
                                                <td>
                                                    <div className="analyze__conf-bar-wrap">
                                                        <div
                                                            className="analyze__conf-bar"
                                                            style={{ width: `${det.confidence * 100}%` }}
                                                        />
                                                        <span>{(det.confidence * 100).toFixed(1)}%</span>
                                                    </div>
                                                </td>
                                                <td className="analyze__mono">
                                                    [{det.bbox.map(v => v.toFixed(0)).join(', ')}]
                                                </td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                        )}

                        {/* Anomaly regions */}
                        {result.results.anomaly_regions.length > 0 && (
                            <div className="card">
                                <h3 className="analyze__section-title">
                                    <BarChart3 size={16} /> Anomaly Regions
                                </h3>
                                <div className="analyze__anomaly-grid">
                                    {result.results.anomaly_regions.slice(0, 6).map((region, i) => (
                                        <div key={i} className="analyze__anomaly-card">
                                            <div className="analyze__anomaly-number">#{i + 1}</div>
                                            <div className="analyze__anomaly-stats">
                                                <div>
                                                    <span className="analyze__anomaly-val">{region.area}</span>
                                                    <span className="analyze__anomaly-lbl">pixels</span>
                                                </div>
                                                <div>
                                                    <span className="analyze__anomaly-val">
                                                        {(region.circularity * 100).toFixed(0)}%
                                                    </span>
                                                    <span className="analyze__anomaly-lbl">circular</span>
                                                </div>
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {/* IP Metrics */}
                        {result.results.ip_metrics && Object.keys(result.results.ip_metrics).length > 0 && (
                            <div className="card">
                                <h3 className="analyze__section-title">
                                    <BarChart3 size={16} /> Processing Metrics
                                </h3>
                                <div className="analyze__metrics-grid">
                                    {Object.entries(result.results.ip_metrics).map(([key, val]) => (
                                        <div key={key} className="analyze__metric">
                                            <span className="analyze__metric-key">
                                                {key.replace(/_/g, ' ')}
                                            </span>
                                            <span className="analyze__metric-val">
                                                {typeof val === 'boolean'
                                                    ? (val ? '✓' : '✗')
                                                    : typeof val === 'number'
                                                        ? val.toFixed(3)
                                                        : String(val)}
                                            </span>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {/* Explanation */}
                        <div className="card analyze__explanation">
                            <h3 className="analyze__section-title">
                                <Eye size={16} /> AI Explanation
                            </h3>
                            <p>{result.results.explanation_text}</p>
                        </div>
                    </div>
                )}
            </div>

            {/* Error */}
            {error && (
                <div className="analyze__error animate-fade-in">
                    <AlertTriangle size={16} />
                    <span>{error}</span>
                </div>
            )}
        </div>
    );
}
