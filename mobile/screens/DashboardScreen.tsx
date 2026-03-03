/**
 * Dashboard Screen — Mobile overview with KPI cards and recent alerts.
 */
import React from 'react';
import { View, Text, ScrollView, StyleSheet, TouchableOpacity } from 'react-native';
import { useTheme } from '../theme';

export default function DashboardScreen() {
    const theme = useTheme();
    const s = styles(theme);

    return (
        <ScrollView style={s.container} contentContainerStyle={s.content}>
            {/* KPI cards */}
            <View style={s.kpiRow}>
                <KpiCard theme={theme} label="Equipment" value="54" color={theme.colors.accent} />
                <KpiCard theme={theme} label="Active Alerts" value="12" color={theme.colors.emergency} />
            </View>
            <View style={s.kpiRow}>
                <KpiCard theme={theme} label="Inspections" value="1,247" color={theme.colors.normal} />
                <KpiCard theme={theme} label="Uptime" value="99.7%" color={theme.colors.normal} />
            </View>

            {/* Recent alerts */}
            <Text style={s.sectionTitle}>Recent Alerts</Text>
            {[
                { equipment: 'Compressor K2', severity: 'emergency', temp: '89.4°C', time: '5m ago' },
                { equipment: 'Bearing B7', severity: 'critical', temp: '58.3°C', time: '12m ago' },
                { equipment: 'Transformer T1', severity: 'warning', temp: '72.1°C', time: '1h ago' },
            ].map((alert, i) => (
                <View key={i} style={[s.alertCard, { borderLeftColor: theme.colors[alert.severity as keyof typeof theme.colors] || theme.colors.accent }]}>
                    <View style={s.alertContent}>
                        <Text style={s.alertName}>{alert.equipment}</Text>
                        <View style={[s.badge, { backgroundColor: (theme.colors as any)[`${alert.severity}Bg`] }]}>
                            <Text style={[s.badgeText, { color: theme.colors[alert.severity as keyof typeof theme.colors] }]}>
                                {alert.severity.toUpperCase()}
                            </Text>
                        </View>
                    </View>
                    <View style={s.alertMeta}>
                        <Text style={s.alertTemp}>{alert.temp}</Text>
                        <Text style={s.alertTime}>{alert.time}</Text>
                    </View>
                </View>
            ))}

            {/* Quick actions */}
            <Text style={s.sectionTitle}>Quick Actions</Text>
            <View style={s.actionsRow}>
                <TouchableOpacity style={[s.actionBtn, { backgroundColor: theme.colors.accentBg }]}>
                    <Text style={[s.actionText, { color: theme.colors.accent }]}>📷 Capture</Text>
                </TouchableOpacity>
                <TouchableOpacity style={[s.actionBtn, { backgroundColor: theme.colors.normalBg }]}>
                    <Text style={[s.actionText, { color: theme.colors.normal }]}>📊 Report</Text>
                </TouchableOpacity>
            </View>
        </ScrollView>
    );
}

function KpiCard({ theme, label, value, color }: any) {
    const s = styles(theme);
    return (
        <View style={s.kpiCard}>
            <Text style={[s.kpiValue, { color }]}>{value}</Text>
            <Text style={s.kpiLabel}>{label}</Text>
        </View>
    );
}

const styles = (theme: any) => StyleSheet.create({
    container: { flex: 1, backgroundColor: theme.colors.bgPrimary },
    content: { padding: theme.spacing.md },
    kpiRow: { flexDirection: 'row', gap: theme.spacing.sm, marginBottom: theme.spacing.sm },
    kpiCard: {
        flex: 1, backgroundColor: theme.colors.bgCard, borderRadius: theme.radius.md,
        padding: theme.spacing.md, borderWidth: 1, borderColor: theme.colors.border,
    },
    kpiValue: { fontSize: 28, fontWeight: '700' },
    kpiLabel: { fontSize: 12, color: theme.colors.textMuted, marginTop: 4 },
    sectionTitle: { fontSize: 16, fontWeight: '600', color: theme.colors.textPrimary, marginTop: theme.spacing.lg, marginBottom: theme.spacing.sm },
    alertCard: {
        backgroundColor: theme.colors.bgCard, borderRadius: theme.radius.sm,
        padding: theme.spacing.md, marginBottom: theme.spacing.sm,
        borderLeftWidth: 3, borderWidth: 1, borderColor: theme.colors.border,
    },
    alertContent: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
    alertName: { fontSize: 15, fontWeight: '600', color: theme.colors.textPrimary },
    badge: { paddingHorizontal: 10, paddingVertical: 3, borderRadius: 12 },
    badgeText: { fontSize: 10, fontWeight: '700' },
    alertMeta: { flexDirection: 'row', justifyContent: 'space-between', marginTop: 6 },
    alertTemp: { fontSize: 13, color: theme.colors.textSecondary, fontFamily: 'monospace' },
    alertTime: { fontSize: 12, color: theme.colors.textMuted },
    actionsRow: { flexDirection: 'row', gap: theme.spacing.sm },
    actionBtn: { flex: 1, padding: theme.spacing.md, borderRadius: theme.radius.md, alignItems: 'center' },
    actionText: { fontSize: 15, fontWeight: '600' },
});
