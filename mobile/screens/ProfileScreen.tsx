/**
 * Profile Screen — User profile and app settings.
 */
import React from 'react';
import { View, Text, ScrollView, StyleSheet, TouchableOpacity } from 'react-native';
import { useTheme } from '../theme';

export default function ProfileScreen() {
    const theme = useTheme();
    const s = styles(theme);

    return (
        <ScrollView style={s.container} contentContainerStyle={s.content}>
            {/* Avatar */}
            <View style={s.avatarSection}>
                <View style={s.avatar}>
                    <Text style={s.avatarText}>JD</Text>
                </View>
                <Text style={s.userName}>John Doe</Text>
                <Text style={s.userRole}>Maintenance Engineer</Text>
            </View>

            {/* Settings */}
            <View style={s.section}>
                <Text style={s.sectionTitle}>Notifications</Text>
                <SettingsRow theme={theme} label="Push Notifications" value="On" />
                <SettingsRow theme={theme} label="Emergency Alerts" value="Always" />
                <SettingsRow theme={theme} label="Vibration" value="On" />
            </View>

            <View style={s.section}>
                <Text style={s.sectionTitle}>Thermal Camera</Text>
                <SettingsRow theme={theme} label="FLIR ONE Connected" value="Yes" ok />
                <SettingsRow theme={theme} label="Color Palette" value="Ironbow" />
                <SettingsRow theme={theme} label="Auto-Upload" value="Wi-Fi only" />
            </View>

            <View style={s.section}>
                <Text style={s.sectionTitle}>System</Text>
                <SettingsRow theme={theme} label="App Version" value="0.2.0" />
                <SettingsRow theme={theme} label="Server" value="Connected" ok />
                <SettingsRow theme={theme} label="Offline Data" value="23 MB" />
            </View>

            <TouchableOpacity style={s.logoutBtn}>
                <Text style={s.logoutText}>Log Out</Text>
            </TouchableOpacity>
        </ScrollView>
    );
}

function SettingsRow({ theme, label, value, ok }: any) {
    const s = styles(theme);
    return (
        <View style={s.settingsRow}>
            <Text style={s.settingsLabel}>{label}</Text>
            <Text style={[s.settingsValue, ok && { color: theme.colors.normal }]}>{value}</Text>
        </View>
    );
}

const styles = (theme: any) => StyleSheet.create({
    container: { flex: 1, backgroundColor: theme.colors.bgPrimary },
    content: { padding: theme.spacing.md },
    avatarSection: { alignItems: 'center', paddingVertical: theme.spacing.xl },
    avatar: {
        width: 72, height: 72, borderRadius: 36,
        backgroundColor: theme.colors.accent, justifyContent: 'center', alignItems: 'center',
    },
    avatarText: { color: '#fff', fontSize: 24, fontWeight: '700' },
    userName: { fontSize: 20, fontWeight: '700', color: theme.colors.textPrimary, marginTop: theme.spacing.sm },
    userRole: { fontSize: 14, color: theme.colors.textSecondary },
    section: {
        backgroundColor: theme.colors.bgCard, borderRadius: theme.radius.md,
        padding: theme.spacing.md, marginBottom: theme.spacing.md,
        borderWidth: 1, borderColor: theme.colors.border,
    },
    sectionTitle: { fontSize: 14, fontWeight: '600', color: theme.colors.textSecondary, marginBottom: theme.spacing.sm },
    settingsRow: {
        flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 10,
        borderBottomWidth: 1, borderBottomColor: theme.colors.border,
    },
    settingsLabel: { fontSize: 14, color: theme.colors.textPrimary },
    settingsValue: { fontSize: 14, color: theme.colors.textSecondary },
    logoutBtn: {
        backgroundColor: theme.colors.emergencyBg, padding: theme.spacing.md,
        borderRadius: theme.radius.md, alignItems: 'center', marginTop: theme.spacing.md,
    },
    logoutText: { color: theme.colors.emergency, fontSize: 16, fontWeight: '600' },
});
