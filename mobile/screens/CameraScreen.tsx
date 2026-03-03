/**
 * Camera Screen — Thermal image capture for field inspections.
 */
import React, { useState } from 'react';
import { View, Text, StyleSheet, TouchableOpacity, Alert } from 'react-native';
import { useTheme } from '../theme';

export default function CameraScreen() {
    const theme = useTheme();
    const s = styles(theme);
    const [capturing, setCapturing] = useState(false);

    const handleCapture = () => {
        setCapturing(true);
        // In production: use react-native-camera or expo-camera
        // with FLIR ONE SDK integration for thermal image capture
        setTimeout(() => {
            setCapturing(false);
            Alert.alert(
                'Image Captured',
                'Thermal image has been captured and sent for AI analysis.',
                [{ text: 'OK' }]
            );
        }, 2000);
    };

    return (
        <View style={s.container}>
            {/* Camera viewfinder placeholder */}
            <View style={s.viewfinder}>
                <View style={s.crosshair}>
                    <View style={[s.crosshairLine, s.crosshairH]} />
                    <View style={[s.crosshairLine, s.crosshairV]} />
                </View>
                <View style={s.tempOverlay}>
                    <Text style={s.tempText}>Center: 52.3°C</Text>
                    <Text style={s.tempRange}>Range: 28.1°C — 87.6°C</Text>
                </View>
                <View style={s.paletteBar}>
                    <Text style={s.paletteLabel}>30°C</Text>
                    <View style={s.gradient} />
                    <Text style={s.paletteLabel}>90°C</Text>
                </View>
            </View>

            {/* Controls */}
            <View style={s.controls}>
                <TouchableOpacity style={s.controlBtn}>
                    <Text style={s.controlIcon}>🎨</Text>
                    <Text style={s.controlText}>Palette</Text>
                </TouchableOpacity>

                <TouchableOpacity
                    style={[s.captureBtn, capturing && s.captureBtnActive]}
                    onPress={handleCapture}
                    disabled={capturing}
                >
                    <View style={s.captureInner}>
                        <Text style={s.captureIcon}>{capturing ? '⏳' : '📸'}</Text>
                    </View>
                </TouchableOpacity>

                <TouchableOpacity style={s.controlBtn}>
                    <Text style={s.controlIcon}>⚙️</Text>
                    <Text style={s.controlText}>Settings</Text>
                </TouchableOpacity>
            </View>

            {/* Info bar */}
            <View style={s.infoBar}>
                <Text style={s.infoText}>FLIR ONE Connected</Text>
                <View style={[s.statusDot, { backgroundColor: theme.colors.normal }]} />
            </View>
        </View>
    );
}

const styles = (theme: any) => StyleSheet.create({
    container: { flex: 1, backgroundColor: theme.colors.bgPrimary },
    viewfinder: {
        flex: 1, backgroundColor: '#000', justifyContent: 'center', alignItems: 'center',
        margin: theme.spacing.md, borderRadius: theme.radius.md, overflow: 'hidden',
    },
    crosshair: { width: 60, height: 60, position: 'relative' },
    crosshairLine: { position: 'absolute', backgroundColor: 'rgba(255,255,255,0.6)' },
    crosshairH: { top: '50%', left: 0, right: 0, height: 1 },
    crosshairV: { left: '50%', top: 0, bottom: 0, width: 1 },
    tempOverlay: { position: 'absolute', top: theme.spacing.md, right: theme.spacing.md, alignItems: 'flex-end' },
    tempText: { color: '#fff', fontSize: 16, fontWeight: '700', fontFamily: 'monospace' },
    tempRange: { color: 'rgba(255,255,255,0.6)', fontSize: 11, marginTop: 2 },
    paletteBar: {
        position: 'absolute', bottom: theme.spacing.md, left: theme.spacing.lg, right: theme.spacing.lg,
        flexDirection: 'row', alignItems: 'center', gap: 8,
    },
    paletteLabel: { color: 'rgba(255,255,255,0.5)', fontSize: 10 },
    gradient: { flex: 1, height: 8, borderRadius: 4, backgroundColor: '#333' },
    controls: {
        flexDirection: 'row', justifyContent: 'space-around', alignItems: 'center',
        paddingVertical: theme.spacing.lg, paddingHorizontal: theme.spacing.xl,
    },
    controlBtn: { alignItems: 'center', gap: 4 },
    controlIcon: { fontSize: 24 },
    controlText: { fontSize: 11, color: theme.colors.textMuted },
    captureBtn: {
        width: 72, height: 72, borderRadius: 36,
        backgroundColor: theme.colors.accent, justifyContent: 'center', alignItems: 'center',
        borderWidth: 4, borderColor: 'rgba(59,130,246,0.3)',
    },
    captureBtnActive: { backgroundColor: theme.colors.warning },
    captureInner: { width: 56, height: 56, borderRadius: 28, backgroundColor: 'rgba(255,255,255,0.15)', justifyContent: 'center', alignItems: 'center' },
    captureIcon: { fontSize: 28 },
    infoBar: {
        flexDirection: 'row', justifyContent: 'center', alignItems: 'center', gap: 8,
        paddingBottom: theme.spacing.lg,
    },
    infoText: { fontSize: 12, color: theme.colors.textMuted },
    statusDot: { width: 8, height: 8, borderRadius: 4 },
});
