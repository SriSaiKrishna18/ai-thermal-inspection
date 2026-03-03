/**
 * Layout — Sidebar navigation + Topbar.
 * Premium dark industrial dashboard shell.
 */
import { useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
    LayoutDashboard, Server, Bell, FileText, Settings,
    ChevronLeft, ChevronRight, Thermometer, Activity,
    Menu, Search, User, ScanLine
} from 'lucide-react';
import './Layout.css';

const navItems = [
    { to: '/', icon: LayoutDashboard, label: 'Dashboard' },
    { to: '/equipment', icon: Server, label: 'Equipment' },
    { to: '/alerts', icon: Bell, label: 'Alerts' },
    { to: '/inspections', icon: FileText, label: 'Inspections' },
    { to: '/analyze', icon: ScanLine, label: 'Analyze' },
    { to: '/settings', icon: Settings, label: 'Settings' },
];

export default function Layout() {
    const [collapsed, setCollapsed] = useState(false);
    const [mobileOpen, setMobileOpen] = useState(false);
    const location = useLocation();

    const pageTitle = navItems.find(n => n.to === location.pathname)?.label || 'ThermalGuard';

    return (
        <div className={`layout ${collapsed ? 'layout--collapsed' : ''}`}>
            {/* ── Sidebar ─────────────────────────────────────────────────── */}
            <aside className={`sidebar ${mobileOpen ? 'sidebar--mobile-open' : ''}`}>
                <div className="sidebar__header">
                    <div className="sidebar__logo">
                        <div className="sidebar__logo-icon">
                            <Thermometer size={22} />
                        </div>
                        {!collapsed && (
                            <div className="sidebar__logo-text">
                                <span className="sidebar__brand">ThermalGuard</span>
                                <span className="sidebar__version">AI v0.2</span>
                            </div>
                        )}
                    </div>
                    <button
                        className="sidebar__toggle"
                        onClick={() => setCollapsed(c => !c)}
                        aria-label="Toggle sidebar"
                    >
                        {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
                    </button>
                </div>

                <nav className="sidebar__nav">
                    {navItems.map(({ to, icon: Icon, label }) => (
                        <NavLink
                            key={to}
                            to={to}
                            className={({ isActive }) =>
                                `sidebar__link ${isActive ? 'sidebar__link--active' : ''}`
                            }
                            onClick={() => setMobileOpen(false)}
                        >
                            <Icon size={20} />
                            {!collapsed && <span>{label}</span>}
                        </NavLink>
                    ))}
                </nav>

                <div className="sidebar__footer">
                    <div className="sidebar__status">
                        <Activity size={14} className="sidebar__status-dot" />
                        {!collapsed && <span>System Online</span>}
                    </div>
                </div>
            </aside>

            {/* ── Mobile overlay ──────────────────────────────────────────── */}
            {mobileOpen && (
                <div className="sidebar__overlay" onClick={() => setMobileOpen(false)} />
            )}

            {/* ── Main content ────────────────────────────────────────────── */}
            <div className="main">
                {/* Topbar */}
                <header className="topbar">
                    <div className="topbar__left">
                        <button className="topbar__menu-btn" onClick={() => setMobileOpen(true)}>
                            <Menu size={20} />
                        </button>
                        <h1 className="topbar__title">{pageTitle}</h1>
                    </div>
                    <div className="topbar__right">
                        <div className="topbar__search">
                            <Search size={16} />
                            <input type="text" placeholder="Search..." className="input" />
                        </div>
                        <button className="topbar__icon-btn">
                            <Bell size={18} />
                            <span className="topbar__badge">3</span>
                        </button>
                        <button className="topbar__icon-btn"><User size={18} /></button>
                    </div>
                </header>

                {/* Page content */}
                <main className="content">
                    <Outlet />
                </main>
            </div>
        </div>
    );
}
