/**
 * App.tsx — Root application with React Router.
 */
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Dashboard from './pages/Dashboard';
import Equipment from './pages/Equipment';
import Alerts from './pages/Alerts';
import Inspections from './pages/Inspections';
import Settings from './pages/Settings';
import Analyze from './pages/Analyze';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Dashboard />} />
          <Route path="/equipment" element={<Equipment />} />
          <Route path="/alerts" element={<Alerts />} />
          <Route path="/inspections" element={<Inspections />} />
          <Route path="/analyze" element={<Analyze />} />
          <Route path="/settings" element={<Settings />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
