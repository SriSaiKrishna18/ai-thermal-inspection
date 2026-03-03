/**
 * API service layer — centralized HTTP client for ThermalGuard backend.
 */

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

// ── Token management ─────────────────────────────────────────────────────
let accessToken: string | null = localStorage.getItem('access_token');

export function setTokens(access: string, refresh: string) {
    accessToken = access;
    localStorage.setItem('access_token', access);
    localStorage.setItem('refresh_token', refresh);
}

export function clearTokens() {
    accessToken = null;
    localStorage.removeItem('access_token');
    localStorage.removeItem('refresh_token');
}

export function getAccessToken() { return accessToken; }

// ── Base fetch wrapper ───────────────────────────────────────────────────
async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        ...(options.headers as Record<string, string> || {}),
    };

    if (accessToken) {
        headers['Authorization'] = `Bearer ${accessToken}`;
    }

    const res = await fetch(`${BASE_URL}${path}`, { ...options, headers });

    if (res.status === 401) {
        clearTokens();
        window.location.href = '/login';
        throw new Error('Unauthorized');
    }

    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.detail || err.error || `HTTP ${res.status}`);
    }

    return res.json();
}

// ── Auth ─────────────────────────────────────────────────────────────────
export const authApi = {
    login: (email: string, password: string) =>
        apiFetch<{ access_token: string; refresh_token: string; expires_in: number }>(
            '/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) }
        ),
    register: (data: { email: string; password: string; full_name?: string }) =>
        apiFetch<any>('/auth/register', { method: 'POST', body: JSON.stringify(data) }),
    me: () => apiFetch<any>('/auth/me'),
};

// ── Equipment ────────────────────────────────────────────────────────────
export const equipmentApi = {
    list: (page = 1, pageSize = 20) =>
        apiFetch<{ items: any[]; total: number; page: number; page_size: number }>(
            `/equipment?page=${page}&page_size=${pageSize}`
        ),
    get: (id: string) => apiFetch<any>(`/equipment/${id}`),
    create: (data: any) =>
        apiFetch<any>('/equipment', { method: 'POST', body: JSON.stringify(data) }),
    update: (id: string, data: any) =>
        apiFetch<any>(`/equipment/${id}`, { method: 'PATCH', body: JSON.stringify(data) }),
};

// ── Inspections ──────────────────────────────────────────────────────────
export const inspectionApi = {
    list: (equipmentId?: string, page = 1) => {
        const params = new URLSearchParams({ page: String(page) });
        if (equipmentId) params.set('equipment_id', equipmentId);
        return apiFetch<{ items: any[]; total: number }>(`/inspections?${params}`);
    },
    get: (id: string) => apiFetch<any>(`/inspections/${id}`),
    upload: (equipmentId: string, file: File) => {
        const form = new FormData();
        form.append('file', file);
        form.append('equipment_id', equipmentId);
        return fetch(`${BASE_URL}/inspections/upload`, {
            method: 'POST',
            headers: { Authorization: `Bearer ${accessToken}` },
            body: form,
        }).then(r => r.json());
    },
};

// ── Alerts ───────────────────────────────────────────────────────────────
export const alertApi = {
    list: (severity?: string) => {
        const params = severity ? `?severity=${severity}` : '';
        return apiFetch<{ items: any[]; total: number; unacknowledged_count: number }>(
            `/alerts${params}`
        );
    },
    acknowledge: (id: string, by: string) =>
        apiFetch<any>(`/alerts/${id}/acknowledge`, {
            method: 'POST', body: JSON.stringify({ acknowledged_by: by }),
        }),
    resolve: (id: string) =>
        apiFetch<any>(`/alerts/${id}/resolve`, { method: 'POST' }),
};

// ── Health ───────────────────────────────────────────────────────────────
export const systemApi = {
    health: () =>
        fetch(`${BASE_URL.replace('/api/v1', '')}/health`).then(r => r.json()),
};
