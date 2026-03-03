/**
 * ThermalGuard Mobile — React Native App Entry Point
 *
 * Cross-platform mobile app for field technicians.
 * Provides on-site thermal inspection, real-time alerts,
 * and offline-capable equipment management.
 */

import React from 'react';
import { NavigationContainer } from '@react-navigation/native';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { StatusBar, Platform } from 'react-native';

// Screens
import DashboardScreen from './screens/DashboardScreen';
import EquipmentScreen from './screens/EquipmentScreen';
import CameraScreen from './screens/CameraScreen';
import AlertsScreen from './screens/AlertsScreen';
import ProfileScreen from './screens/ProfileScreen';

// Theme
import { ThemeProvider, darkTheme } from './theme';

const Tab = createBottomTabNavigator();
const Stack = createNativeStackNavigator();

function MainTabs() {
    return (
        <Tab.Navigator
            screenOptions={{
                tabBarStyle: {
                    backgroundColor: darkTheme.colors.bgSecondary,
                    borderTopColor: darkTheme.colors.border,
                    paddingBottom: Platform.OS === 'ios' ? 20 : 8,
                    height: Platform.OS === 'ios' ? 85 : 65,
                },
                tabBarActiveTintColor: darkTheme.colors.accent,
                tabBarInactiveTintColor: darkTheme.colors.textMuted,
                headerStyle: { backgroundColor: darkTheme.colors.bgSecondary },
                headerTintColor: darkTheme.colors.textPrimary,
            }}
        >
            <Tab.Screen name="Dashboard" component={DashboardScreen} />
            <Tab.Screen name="Equipment" component={EquipmentScreen} />
            <Tab.Screen name="Capture" component={CameraScreen} />
            <Tab.Screen name="Alerts" component={AlertsScreen} />
            <Tab.Screen name="Profile" component={ProfileScreen} />
        </Tab.Navigator>
    );
}

export default function App() {
    return (
        <ThemeProvider theme={darkTheme}>
            <StatusBar barStyle="light-content" backgroundColor={darkTheme.colors.bgPrimary} />
            <NavigationContainer>
                <Stack.Navigator screenOptions={{ headerShown: false }}>
                    <Stack.Screen name="Main" component={MainTabs} />
                </Stack.Navigator>
            </NavigationContainer>
        </ThemeProvider>
    );
}
