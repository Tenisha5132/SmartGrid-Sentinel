// src/components/OverviewPage.tsx
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, PieChart, Pie, Cell, Legend,
} from 'recharts';
import { AppData } from '../App';

interface Props { data: AppData }

const CLASS_COLORS: Record<string, string> = {
  Normal:  '#34d399',
  Attack:  '#f87171',
  FDIA:    '#fb923c',
  Scaling: '#a78bfa',
  Replay:  '#ec4899',
  Spike:   '#fbbf24',
};

export default function OverviewPage({ data }: Props) {
  const rounds = data.fl?.rounds ?? [];
  const lastRound = rounds.length ? rounds[rounds.length - 1] : null;
  const baseline = data.baseline?.final_metrics;

  const typeCounts: Record<string, number> = {};
  for (const e of data.twin) {
    const t = e.predicted_class ?? 'Unknown';
    typeCounts[t] = (typeCounts[t] ?? 0) + 1;
  }
  const pieData = Object.entries(typeCounts).map(([name, value]) => ({ name, value }));

  const flaggedEvents = data.twin.filter(e => e.flagged);
  const isolations = data.ara.filter(a => a.to_state === 'isolated').length;

  const chartData = rounds.map(r => ({
    round:    r.round,
    accuracy: +(r.accuracy * 100).toFixed(2),
    f1:       +(r.f1 * 100).toFixed(2),
  }));

  return (
    <>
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
          <div className="metric-sub">
            {lastRound?.pr_auc != null ? `PR-AUC ${(lastRound.pr_auc * 100).toFixed(1)}%` : 'Weighted avg'}
          </div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--purple)'} as React.CSSProperties}>
          <div className="metric-icon">🔄</div>
          <div className="metric-value">{rounds.length} / 10</div>
          <div className="metric-label">FL Rounds Done</div>
          <div className="metric-sub">{data.fl?.strategy ?? 'fedavg'} ({lastRound?.clients ?? '—'} clients)</div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--red)'} as React.CSSProperties}>
          <div className="metric-icon">🚨</div>
          <div className="metric-value">{flaggedEvents.length}</div>
          <div className="metric-label">Flagged Flows</div>
          <div className="metric-sub">{isolations} ARA isolations</div>
        </div>

        <div className="metric-card" style={{'--accent': 'var(--green)'} as React.CSSProperties}>
          <div className="metric-icon">🔒</div>
          <div className="metric-value">100%</div>
          <div className="metric-label">Data Locality</div>
          <div className="metric-sub">Raw telemetry never shared</div>
        </div>
      </div>

      <div className="grid-2-1">
        <div className="card">
          <div className="card-title">FL Accuracy &amp; F1 Over Rounds</div>
          {chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={chartData} margin={{ top: 4, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="round" label={{ value: 'Round', position: 'insideBottom', offset: -2 }} />
                <YAxis domain={[70, 100]} tickFormatter={v => v + '%'} />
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
          <div className="card-title">Predicted Class Breakdown</div>
          {pieData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <PieChart>
                <Pie data={pieData} cx="50%" cy="45%" innerRadius={55} outerRadius={90}
                  dataKey="value" nameKey="name" paddingAngle={2}>
                  {pieData.map(entry => (
                    <Cell key={entry.name} fill={CLASS_COLORS[entry.name] ?? '#64748b'} />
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

      {baseline && (
        <div className="card mb-20">
          <div className="card-title">Baseline vs FL Model (Real Values)</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th><th>Accuracy</th><th>F1</th><th>Attack Recall</th><th>PR-AUC</th><th>FPR</th><th>Samples</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><span className="badge badge-yellow">Centralized Baseline</span></td>
                <td style={{color:'var(--teal)'}}>{(baseline.accuracy * 100).toFixed(2)}%</td>
                <td>{(baseline.f1_weighted * 100).toFixed(2)}%</td>
                <td>{baseline.attack_recall != null ? (baseline.attack_recall * 100).toFixed(2) + '%' : '—'}</td>
                <td>{baseline.pr_auc != null ? (baseline.pr_auc * 100).toFixed(2) + '%' : '—'}</td>
                <td>{baseline.fpr != null ? (baseline.fpr * 100).toFixed(2) + '%' : '—'}</td>
                <td>{baseline.n_samples?.toLocaleString()}</td>
              </tr>
              {lastRound && (
                <tr>
                  <td><span className="badge badge-green">FL + Digital Twin ({data.fl?.strategy ?? 'fedavg'})</span></td>
                  <td style={{color:'var(--teal)'}}>{(lastRound.accuracy * 100).toFixed(2)}%</td>
                  <td>{(lastRound.f1 * 100).toFixed(2)}%</td>
                  <td>{lastRound.attack_recall != null ? (lastRound.attack_recall * 100).toFixed(2) + '%' : '—'}</td>
                  <td>{lastRound.pr_auc != null ? (lastRound.pr_auc * 100).toFixed(2) + '%' : '—'}</td>
                  <td>{lastRound.fpr != null ? (lastRound.fpr * 100).toFixed(2) + '%' : '—'}</td>
                  <td>—</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      <div className="card">
        <div className="card-title">Recent Flagged Events</div>
        {flaggedEvents.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>No flagged events in twin_events.json yet.</p>
        ) : (
          <table className="data-table">
            <thead>
              <tr><th>Tick</th><th>Substation</th><th>True Class</th><th>Predicted</th><th>Risk</th><th>Confidence</th><th>Injected</th></tr>
            </thead>
            <tbody>
              {flaggedEvents.slice(-12).reverse().map((e, i) => (
                <tr key={i}>
                  <td>T{String(e.tick).padStart(2, '0')}</td>
                  <td>{e.substation}</td>
                  <td>{e.true_class}</td>
                  <td><span className="badge badge-red">{e.predicted_class}</span></td>
                  <td>{e.risk.toFixed(3)}</td>
                  <td>{(e.confidence * 100).toFixed(1)}%</td>
                  <td>{e.was_injected ? <span className="badge badge-yellow">YES</span> : 'FP'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
