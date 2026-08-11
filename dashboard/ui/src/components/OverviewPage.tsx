// src/components/OverviewPage.tsx
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, PieChart, Pie, Cell, Legend,
} from 'recharts';
import { AppData } from '../App';

interface Props { data: AppData }

const ATTACK_COLORS: Record<string, string> = {
  Normal:  '#34d399',
  DoS:     '#f87171',
  Probe:   '#fb923c',
  R2L:     '#a78bfa',
  Botnet:  '#ec4899',
  U2R:     '#fbbf24',
};

export default function OverviewPage({ data }: Props) {
  const rounds = data.fl?.rounds ?? [];
  const lastRound = rounds.length ? rounds[rounds.length - 1] : null;
  const baseline = data.baseline?.final_metrics;

  // Count attack types from twin events
  const typeCounts: Record<string, number> = {};
  for (const e of data.twin) {
    const t = (e.traffic_type as string) ?? 'Unknown';
    typeCounts[t] = (typeCounts[t] ?? 0) + 1;
  }
  const pieData = Object.entries(typeCounts).map(([name, value]) => ({ name, value }));

  const flaggedCount = data.twin.filter(e => e.flagged).length;

  const chartData = rounds.map(r => ({
    round:    r.round,
    accuracy: +(r.accuracy * 100).toFixed(2),
    f1:       +(r.f1 * 100).toFixed(2),
  }));

  return (
    <>
      {/* Metric cards */}
      <div className="metrics-grid">
        <div className="metric-card" style={{'--accent': 'var(--teal)'} as React.CSSProperties}>
          <div className="metric-icon">🎯</div>
          <div className="metric-value">
            {lastRound ? (lastRound.accuracy * 100).toFixed(2) + '%' : '—'}
          </div>
          <div className="metric-label">Global Accuracy</div>
          <div className="metric-sub">Round {lastRound?.round ?? '—'} / {rounds.length}</div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--blue)'} as React.CSSProperties}>
          <div className="metric-icon">📊</div>
          <div className="metric-value">
            {lastRound ? (lastRound.f1 * 100).toFixed(2) + '%' : '—'}
          </div>
          <div className="metric-label">F1 Score</div>
          <div className="metric-sub">Weighted average</div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--purple)'} as React.CSSProperties}>
          <div className="metric-icon">🔄</div>
          <div className="metric-value">{rounds.length} / 10</div>
          <div className="metric-label">FL Rounds Done</div>
          <div className="metric-sub">{lastRound?.clients ?? '—'} clients</div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--red)'} as React.CSSProperties}>
          <div className="metric-icon">🚨</div>
          <div className="metric-value">{flaggedCount}</div>
          <div className="metric-label">Attack Alerts</div>
          <div className="metric-sub">From {data.twin.length} events</div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--green)'} as React.CSSProperties}>
          <div className="metric-icon">🔒</div>
          <div className="metric-value">100%</div>
          <div className="metric-label">Privacy Score</div>
          <div className="metric-sub">No raw data shared</div>
        </div>
      </div>

      {/* Charts row */}
      <div className="grid-2-1">
        <div className="card">
          <div className="card-title">FL Accuracy &amp; F1 Over Rounds</div>
          {chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={chartData} margin={{ top: 4, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="round" label={{ value: 'Round', position: 'insideBottom', offset: -2 }} />
                <YAxis domain={[95, 100]} tickFormatter={v => v + '%'} />
                <Tooltip formatter={(v: number) => v.toFixed(2) + '%'} contentStyle={{ background: '#0f1c35', border: '1px solid #1e3a6e' }} />
                <Legend />
                <Line type="monotone" dataKey="accuracy" stroke="#2dd4bf" strokeWidth={2} dot={{ r: 4, fill: '#2dd4bf' }} name="Accuracy" />
                <Line type="monotone" dataKey="f1"       stroke="#60a5fa" strokeWidth={2} dot={{ r: 3, fill: '#60a5fa' }} strokeDasharray="5 3" name="F1 Score" />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', padding: '20px 0' }}>
              No FL rounds yet. Run the server + clients to generate real data.
            </p>
          )}
        </div>

        <div className="card">
          <div className="card-title">Traffic Breakdown</div>
          {pieData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <PieChart>
                <Pie data={pieData} cx="50%" cy="45%" innerRadius={55} outerRadius={90}
                  dataKey="value" nameKey="name" paddingAngle={2}>
                  {pieData.map(entry => (
                    <Cell key={entry.name} fill={ATTACK_COLORS[entry.name] ?? '#64748b'} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ background: '#0f1c35', border: '1px solid #1e3a6e' }} />
                <Legend iconType="circle" iconSize={8} />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', padding: '20px 0' }}>
              No twin events yet. Run the Digital Twin simulator.
            </p>
          )}
        </div>
      </div>

      {/* Baseline comparison */}
      {baseline && (
        <div className="card mb-20">
          <div className="card-title">Baseline vs FL Model (Real Values)</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th><th>Accuracy</th><th>F1</th><th>Precision</th><th>Recall</th><th>Samples</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><span className="badge badge-yellow">Centralized Baseline</span></td>
                <td style={{color:'var(--teal)'}}>{(baseline.accuracy * 100).toFixed(2)}%</td>
                <td>{(baseline.f1_weighted * 100).toFixed(2)}%</td>
                <td>{(baseline.precision_weighted * 100).toFixed(2)}%</td>
                <td>{(baseline.recall_weighted * 100).toFixed(2)}%</td>
                <td>{baseline.n_samples?.toLocaleString()}</td>
              </tr>
              {lastRound && (
                <tr>
                  <td><span className="badge badge-green">FL + Digital Twin (Ours)</span></td>
                  <td style={{color:'var(--teal)'}}>{(lastRound.accuracy * 100).toFixed(2)}%</td>
                  <td>{(lastRound.f1 * 100).toFixed(2)}%</td>
                  <td>—</td><td>—</td><td>—</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* Recent alerts */}
      <div className="card">
        <div className="card-title">Recent Attack Events</div>
        {data.twin.filter(e => e.traffic_type !== 'Normal').length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>No attack events in twin_events.json yet.</p>
        ) : (
          <table className="data-table">
            <thead>
              <tr><th>Timestamp</th><th>Substation</th><th>Type</th><th>Anomaly Score</th><th>Severity</th></tr>
            </thead>
            <tbody>
              {data.twin
                .filter(e => e.traffic_type !== 'Normal')
                .slice(-12)
                .reverse()
                .map((e, i) => (
                  <tr key={i}>
                    <td>{e.timestamp ? String(e.timestamp).slice(0, 19) : '—'}</td>
                    <td>{String(e.substation_id ?? '—')}</td>
                    <td>
                      <span className={`badge ${e.traffic_type === 'DoS' ? 'badge-red' : e.traffic_type === 'Probe' ? 'badge-yellow' : 'badge-blue'}`}>
                        {String(e.traffic_type ?? '—')}
                      </span>
                    </td>
                    <td>{typeof e.anomaly_score === 'number' ? e.anomaly_score.toFixed(3) : '—'}</td>
                    <td>{String(e.severity ?? '—')}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
