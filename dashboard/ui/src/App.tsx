import { useState, useEffect, useCallback } from 'react';
import { Activity, Zap, Shield, Radio, GitBranch, Server, RefreshCw, Cpu } from 'lucide-react';
import { api, FLMetrics, BaselineMetrics, TwinEvent, ARAAction, NodeStatus } from './api';
import OverviewPage from './components/OverviewPage';
import FLTrainingPage from './components/FLTrainingPage';
import AttackAnalysisPage from './components/AttackAnalysisPage';
import DigitalTwinPage from './components/DigitalTwinPage';
import NodeStatusPage from './components/NodeStatusPage';

type Page = 'Overview' | 'FL Training' | 'Attack Analysis' | 'Digital Twin' | 'Node Status';

const NAV: { id: Page; icon: React.ReactNode; label: string }[] = [
  { id: 'Overview',        icon: <Activity size={15}/>,   label: 'Overview'        },
  { id: 'FL Training',     icon: <GitBranch size={15}/>,  label: 'FL Training'     },
  { id: 'Attack Analysis', icon: <Shield size={15}/>,     label: 'Attack Analysis' },
  { id: 'Digital Twin',    icon: <Cpu size={15}/>,        label: 'Digital Twin'    },
  { id: 'Node Status',     icon: <Radio size={15}/>,      label: 'Node Status'     },
];

const PAGE_META: Record<Page, { title: string; sub: string }> = {
  'Overview':        { title: '⚡ SmartGrid Sentinel Dashboard',  sub: 'Resilient Federated Learning & Digital Twin Security — live from results/' },
  'FL Training':     { title: '🔄 Federated Learning Training',   sub: 'Per-round accuracy, F1, Attack Recall & PR-AUC from fl_metrics.json' },
  'Attack Analysis': { title: '🚨 Attack Analysis',               sub: 'Detection breakdown & confusion matrix from baseline_metrics.json & twin_events.json' },
  'Digital Twin':    { title: '🔗 Digital Twin & ARA Monitor',    sub: 'Calibrated risk stream, IEEE 14-Bus safety & MITRE ICS ARA actions' },
  'Node Status':     { title: '📡 Substation Node Status',        sub: 'Per-client status parsed from logs/client_*.log' },
};

export interface AppData {
  fl:       FLMetrics | null;
  baseline: BaselineMetrics | null;
  twin:     TwinEvent[];
  ara:      ARAAction[];
  nodes:    NodeStatus | null;
  lastUpdated: string;
  loading: boolean;
  apiError: boolean;
}

export default function App() {
  const [page, setPage]   = useState<Page>('Overview');
  const [data, setData]   = useState<AppData>({
    fl: null, baseline: null, twin: [], ara: [], nodes: null,
    lastUpdated: '—', loading: true, apiError: false,
  });

  const fetchAll = useCallback(async () => {
    try {
      const [fl, baseline, twin, ara, nodes] = await Promise.all([
        api.flMetrics(),
        api.baseline(),
        api.twinEvents(4500),
        api.araActions(),
        api.nodeStatus(),
      ]);
      setData({
        fl, baseline, twin, ara, nodes,
        lastUpdated: new Date().toLocaleTimeString(),
        loading: false,
        apiError: false,
      });
    } catch {
      setData(prev => ({ ...prev, loading: false, apiError: true }));
    }
  }, []);

  useEffect(() => {
    fetchAll();
    const id = setInterval(fetchAll, 3000);
    return () => clearInterval(id);
  }, [fetchAll]);

  const meta = PAGE_META[page];

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="sidebar-logo">
          <h1><Zap size={18} /> SmartGrid FL</h1>
          <p>Privacy-Preserving<br/>Cyberattack Detection</p>
        </div>

        <div className="sidebar-section">
          <div className="sidebar-label">Navigation</div>
          {NAV.map(n => (
            <div
              key={n.id}
              className={`nav-item ${page === n.id ? 'active' : ''}`}
              onClick={() => setPage(n.id)}
            >
              {n.icon} {n.label}
            </div>
          ))}
        </div>

        <div className="sidebar-info">
          <div className="info-row">
            <span className="pulse-dot" />
            <span>FL Server: 127.0.0.1:8080</span>
          </div>
          <div className="info-row">
            <Server size={11} style={{color:'var(--text-muted)'}}/>
            <span>API: 127.0.0.1:8000</span>
          </div>
          <div className="info-row">
            <Shield size={11} style={{color:'var(--text-muted)'}}/>
            <span>No raw data shared</span>
          </div>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div>
            <h2>{meta.title}</h2>
            <p>{meta.sub}</p>
          </div>
          <div className="topbar-right">
            {data.apiError ? (
              <span className="badge badge-red">⚠ API offline — start api.py</span>
            ) : (
              <span className="refresh-badge">
                <RefreshCw size={10} /> Live · {data.lastUpdated}
              </span>
            )}
          </div>
        </header>

        <div className="page-content">
          {data.loading && !data.apiError && (
            <div className="banner banner-info">
              <span className="spinner" /> Connecting to API…
            </div>
          )}
          {data.apiError && (
            <div className="banner banner-warn">
              ⚠ Cannot reach FastAPI backend. Run:{' '}
              <code style={{fontFamily:'var(--font-mono)', background:'rgba(0,0,0,0.3)', padding:'1px 6px', borderRadius:4}}>
                bash start_dashboard.sh
              </code>
            </div>
          )}

          {page === 'Overview'        && <OverviewPage data={data} />}
          {page === 'FL Training'     && <FLTrainingPage data={data} />}
          {page === 'Attack Analysis' && <AttackAnalysisPage data={data} />}
          {page === 'Digital Twin'    && <DigitalTwinPage data={data} />}
          {page === 'Node Status'     && <NodeStatusPage data={data} />}
        </div>
      </div>
    </div>
  );
}
