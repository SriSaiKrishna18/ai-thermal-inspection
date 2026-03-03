/**
 * Alerts Screen — Real-time alert feed with acknowledge/resolve actions.
 */
import React, { useState } from 'react';
import { View, Text, FlatList, StyleSheet, TouchableOpacity } from 'react-native';
import { useTheme } from '../theme';

const mockAlerts = [
    { id: 'a1', equipment: 'Compressor K2', severity: 'emergency', score: 92, temp: 89.4, delta: 34.4, time: '5m ago', acknowledged: false },
    { id: 'a2', equipment: 'Bearing B7', severity: 'critical', score: 68, temp: 58.3, delta: 20.3, time: '12m ago', acknowledged: false },
    { id: 'a3', equipment: 'Transformer T1', severity: 'warning', score: 42, temp: 72.1, delta: 17.1, time: '1h ago', acknowledged: true },
    { id: 'a4', equipment: 'Breaker CB4', severity: 'warning', score: 38, temp: 45.8, delta: 10.8, time: '2h ago', acknowledged: true },
];

export default function AlertsScreen() {
    const theme = useTheme();
    const s = styles(theme);
    const [alerts, setAlerts] = useState(mockAlerts);

    const handleAck = (id: string) => {
        setAlerts(prev => prev.map(a => a.id === id ? { ...a, acknowledged: true } : a));
    };

    return (
        <View style={s.container}>
            {/* Summary */}
            <View style={s.summary}>
                <View style={[s.summaryItem, { backgroundColor: theme.colors.emergencyBg }]}>
                    <Text style={[s.summaryCount, { color: theme.colors.emergency }]}>
                        {alerts.filter(a => a.severity === 'emergency').length}
                    </Text>
                    <Text style={s.summaryLabel}>Emergency</Text>
                </View>
                <View style={[s.summaryItem, { backgroundColor: theme.colors.criticalBg }]}>
                    <Text style={[s.summaryCount, { color: theme.colors.critical }]}>
                        {alerts.filter(a => a.severity === 'critical').length}
                    </Text>
                    <Text style={s.summaryLabel}>Critical</Text>
                </View>
                <View style={[s.summaryItem, { backgroundColor: theme.colors.warningBg }]}>
                    <Text style={[s.summaryCount, { color: theme.colors.warning }]}>
                        {alerts.filter(a => a.severity === 'warning').length}
                    </Text>
                    <Text style={s.summaryLabel}>Warning</Text>
                </View>
            </View>

            <FlatList
                data={alerts}
                keyExtractor={item => item.id}
                contentContainerStyle={s.list}
                renderItem={({ item }) => (
                    <View style={[s.card, { borderLeftColor: theme.colors[item.severity as keyof typeof theme.colors] || theme.colors.border }]}>
                        <View style={s.cardTop}>
                            <Text style={s.equipment}>{item.equipment}</Text>
                            <View style={[s.badge, { backgroundColor: (theme.colors as any)[`${item.severity}Bg`] }]}>
                                <Text style={[s.badgeText, { color: theme.colors[item.severity as keyof typeof theme.colors] }]}>
                                    {item.severity.toUpperCase()}
                                </Text>
                            </View>
                        </View>
                        <View style={s.cardMeta}>
                            <Text style={s.metaText}>🌡️ {item.temp.toFixed(1)}°C</Text>
                            <Text style={s.metaText}>ΔT: +{item.delta.toFixed(1)}°C</Text>
                            <Text style={s.metaText}>Score: {item.score}/100</Text>
                        </View>
                        <View style={s.cardActions}>
                            <Text style={s.timeText}>{item.time}</Text>
                            {!item.acknowledged && (
                                <TouchableOpacity style={s.ackBtn} onPress={() => handleAck(item.id)}>
                                    <Text style={s.ackBtnText}>Acknowledge</Text>
                                </TouchableOpacity>
                            )}
                            {item.acknowledged && (
                                <Text style={s.ackDone}>✓ Acknowledged</Text>
                            )}
                        </View>
                    </View>
                )}
            />
        </View>
    );
}

const styles = (theme: any) => StyleSheet.create({
    container: { flex: 1, backgroundColor: theme.colors.bgPrimary },
    summary: { flexDirection: 'row', gap: theme.spacing.sm, padding: theme.spacing.md },
    summaryItem: { flex: 1, padding: theme.spacing.sm, borderRadius: theme.radius.sm, alignItems: 'center' },
    summaryCount: { fontSize: 22, fontWeight: '700' },
    summaryLabel: { fontSize: 10, color: theme.colors.textMuted, marginTop: 2 },
    list: { paddingHorizontal: theme.spacing.md },
    card: {
        backgroundColor: theme.colors.bgCard, borderRadius: theme.radius.sm,
        padding: theme.spacing.md, marginBottom: theme.spacing.sm,
        borderLeftWidth: 3, borderWidth: 1, borderColor: theme.colors.border,
    },
    cardTop: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
    equipment: { fontSize: 15, fontWeight: '600', color: theme.colors.textPrimary },
    badge: { paddingHorizontal: 10, paddingVertical: 3, borderRadius: 12 },
    badgeText: { fontSize: 10, fontWeight: '700' },
    cardMeta: { flexDirection: 'row', gap: 12, marginTop: 8 },
    metaText: { fontSize: 12, color: theme.colors.textSecondary, fontFamily: 'monospace' },
    cardActions: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginTop: 10 },
    timeText: { fontSize: 11, color: theme.colors.textMuted },
    ackBtn: {
        backgroundColor: theme.colors.accentBg, paddingHorizontal: 14, paddingVertical: 6,
        borderRadius: theme.radius.sm,
    },
    ackBtnText: { fontSize: 12, fontWeight: '600', color: theme.colors.accent },
    ackDone: { fontSize: 12, color: theme.colors.normal },
});
