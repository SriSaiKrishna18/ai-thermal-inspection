/**
 * API service for React Native — mirrors the web API layer.
 */

const BASE_URL = __DEV__
    ? 'http://localhost:8000/api/v1'
    : 'https://api.thermalguard.ai/api/v1';

import AsyncStorage from '@react-native-async-storage/async-storage';

let accessToken: string | null = null;

export async function loadToken() {
    accessToken = await AsyncStorage.getItem('access_token');
}

export async function setTokens(access: string, refresh: string) {
    accessToken = access;
    await AsyncStorage.setItem('access_token', access);
    await AsyncStorage.setItem('refresh_token', refresh);
}

export async function clearTokens() {
    accessToken = null;
    await AsyncStorage.removeItem('access_token');
    await AsyncStorage.removeItem('refresh_token');
}

async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        ...(options.headers as Record<string, string> || {}),
    };
    if (accessToken) headers['Authorization'] = `Bearer ${accessToken}`;

    const res = await fetch(`${BASE_URL}${path}`, { ...options, headers });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.detail || err.error || `HTTP ${res.status}`);
    }
    return res.json();
}

export const authApi = {
    login: (email: string, password: string) =>
        apiFetch<{ access_token: string; refresh_token: string }>('/auth/login', {
            method: 'POST', body: JSON.stringify({ email, password }),
        }),
};

export const equipmentApi = {
    list: (page = 1) => apiFetch<{ items: any[]; total: number }>(`/equipment?page=${page}`),
    get: (id: string) => apiFetch<any>(`/equipment/${id}`),
};

export const alertApi = {
    list: () => apiFetch<{ items: any[]; total: number; unacknowledged_count: number }>('/alerts'),
    acknowledge: (id: string, by: string) =>
        apiFetch<any>(`/alerts/${id}/acknowledge`, {
            method: 'POST', body: JSON.stringify({ acknowledged_by: by }),
        }),
};

export const inspectionApi = {
    upload: async (equipmentId: string, imageUri: string) => {
        const form = new FormData();
        form.append('file', { uri: imageUri, type: 'image/jpeg', name: 'thermal.jpg' } as any);
        form.append('equipment_id', equipmentId);
        const res = await fetch(`${BASE_URL}/inspections/upload`, {
            method: 'POST',
            headers: { Authorization: `Bearer ${accessToken}` },
            body: form,
        });
        return res.json();
    },
};
