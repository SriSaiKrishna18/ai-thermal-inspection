/**
 * Equipment Screen — Searchable equipment list with status indicators.
 */
import React, { useState } from 'react';
import { View, Text, FlatList, TextInput, StyleSheet, TouchableOpacity } from 'react-native';
import { useTheme } from '../theme';

const mockEquipment = [
    { id: 'eq-001', name: 'Motor A1', type: 'motor', status: 'active', temp: 48.2, severity: 'normal' },
    { id: 'eq-002', name: 'Transformer T1', type: 'transformer', status: 'active', temp: 72.1, severity: 'warning' },
    { id: 'eq-003', name: 'Bearing B7', type: 'bearing', status: 'active', temp: 58.3, severity: 'critical' },
    { id: 'eq-004', name: 'Panel C1', type: 'electrical_panel', status: 'maintenance', temp: 32.1, severity: 'normal' },
    { id: 'eq-005', name: 'Compressor K2', type: 'compressor', status: 'active', temp: 89.4, severity: 'emergency' },
    { id: 'eq-006', name: 'Pump P3', type: 'pump', status: 'active', temp: 52.7, severity: 'normal' },
];

export default function EquipmentScreen() {
    const theme = useTheme();
    const s = styles(theme);
    const [search, setSearch] = useState('');

    const filtered = mockEquipment.filter(eq =>
        eq.name.toLowerCase().includes(search.toLowerCase())
    );

    return (
        <View style={s.container}>
            <TextInput
                style={s.searchInput}
                placeholder="Search equipment..."
                placeholderTextColor={theme.colors.textMuted}
                value={search}
                onChangeText={setSearch}
            />
            <FlatList
                data={filtered}
                keyExtractor={item => item.id}
                contentContainerStyle={s.list}
                renderItem={({ item }) => (
                    <TouchableOpacity style={s.card}>
                        <View style={s.cardTop}>
                            <Text style={s.name}>{item.name}</Text>
                            <View style={[s.badge, { backgroundColor: (theme.colors as any)[`${item.severity}Bg`] }]}>
                                <Text style={[s.badgeText, { color: theme.colors[item.severity as keyof typeof theme.colors] }]}>
                                    {item.severity.toUpperCase()}
                                </Text>
                            </View>
                        </View>
                        <View style={s.cardBottom}>
                            <Text style={s.type}>{item.type.replace('_', ' ')}</Text>
                            <Text style={s.temp}>{item.temp.toFixed(1)}°C</Text>
                            <View style={[s.statusDot, { backgroundColor: item.status === 'active' ? theme.colors.normal : theme.colors.warning }]} />
                            <Text style={s.status}>{item.status}</Text>
                        </View>
                    </TouchableOpacity>
                )}
            />
        </View>
    );
}

const styles = (theme: any) => StyleSheet.create({
    container: { flex: 1, backgroundColor: theme.colors.bgPrimary },
    searchInput: {
        margin: theme.spacing.md, padding: theme.spacing.sm + 4,
        backgroundColor: theme.colors.bgCard, borderRadius: theme.radius.sm,
        borderWidth: 1, borderColor: theme.colors.border,
        color: theme.colors.textPrimary, fontSize: 14,
    },
    list: { paddingHorizontal: theme.spacing.md },
    card: {
        backgroundColor: theme.colors.bgCard, borderRadius: theme.radius.sm,
        padding: theme.spacing.md, marginBottom: theme.spacing.sm,
        borderWidth: 1, borderColor: theme.colors.border,
    },
    cardTop: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
    cardBottom: { flexDirection: 'row', alignItems: 'center', gap: 12, marginTop: 8 },
    name: { fontSize: 16, fontWeight: '600', color: theme.colors.textPrimary },
    type: { fontSize: 13, color: theme.colors.textSecondary, textTransform: 'capitalize' },
    temp: { fontSize: 13, color: theme.colors.textSecondary, fontFamily: 'monospace' },
    statusDot: { width: 8, height: 8, borderRadius: 4 },
    status: { fontSize: 12, color: theme.colors.textMuted, textTransform: 'capitalize' },
    badge: { paddingHorizontal: 10, paddingVertical: 3, borderRadius: 12 },
    badgeText: { fontSize: 10, fontWeight: '700' },
});
