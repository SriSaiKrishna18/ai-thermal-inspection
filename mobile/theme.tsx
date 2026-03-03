/**
 * ThermalGuard Mobile — Design System / Theme
 */

import React, { createContext, useContext } from 'react';

export const darkTheme = {
    colors: {
        bgPrimary: '#0f1117',
        bgSecondary: '#151822',
        bgCard: '#1a1f2e',
        bgElevated: '#222738',
        bgHover: '#2a3040',

        border: '#2a2f3d',
        borderLight: '#353b4d',

        textPrimary: '#e8ecf4',
        textSecondary: '#8b95a8',
        textMuted: '#5c6478',

        normal: '#10b981',
        normalBg: 'rgba(16,185,129,0.12)',
        warning: '#f59e0b',
        warningBg: 'rgba(245,158,11,0.12)',
        critical: '#f97316',
        criticalBg: 'rgba(249,115,22,0.12)',
        emergency: '#ef4444',
        emergencyBg: 'rgba(239,68,68,0.12)',

        accent: '#3b82f6',
        accentBg: 'rgba(59,130,246,0.12)',

        thermalCold: '#3b82f6',
        thermalWarm: '#f59e0b',
        thermalHot: '#ef4444',
    },
    spacing: {
        xs: 4, sm: 8, md: 16, lg: 24, xl: 32, xxl: 48,
    },
    radius: {
        sm: 6, md: 10, lg: 16, full: 9999,
    },
    fonts: {
        regular: 'Inter-Regular',
        medium: 'Inter-Medium',
        semibold: 'Inter-SemiBold',
        bold: 'Inter-Bold',
        mono: 'JetBrainsMono-Regular',
    },
};

export type Theme = typeof darkTheme;

const ThemeContext = createContext<Theme>(darkTheme);

export function ThemeProvider({ theme, children }: { theme: Theme; children: React.ReactNode }) {
    return <ThemeContext.Provider value={theme}>{children}</ThemeContext.Provider>;
}

export function useTheme() { return useContext(ThemeContext); }
