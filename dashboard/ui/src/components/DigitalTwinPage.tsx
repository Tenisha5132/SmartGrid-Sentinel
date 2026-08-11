// src/components/DigitalTwinPage.tsx
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, ScatterChart, Scatter,
} from 'recharts';
import { AppData } from '../App';

interface Props { data: AppData }

const ATTACK_COLORS: Record<string, string> = {
  Normal:'#34d399', DoS:'#f87171', Probe:'#fb923c', R2L:'#a78bfa', Botnet:'#ec4899',
};

export default function DigitalTwinPage({ data }: Props) {
  const twin = data.twin;

  // Count per substation per type
  const subMap: Record<string, Record<string, number | string>> = {};
  for (const e of twin) {
    const sub  = String(e.substation_id ?? 'Unknown');
    const type = String(e.traffic_type   ?? 'Unknown');
    if (!subMap[sub]) subMap[sub] = { sub };
    subMap[sub][type] = ((subMap[sub][type] as number) ?? 0) + 1;
  }
  const subData = Object.values(subMap) as Record<string, number | string>[];
  const allTypes = [...new Set(twin.map(e => String(e.traffic_type ?? 'Unknown')))];

  // Scatter: anomaly score vs src_bytes
  const scatterData = twin
    .filter(e => typeof e.anomaly_score === 'number' && typeof e.src_bytes === 'number')
    .slice(-200)
    .map(e => ({
      score: e.anomaly_score as number,
      bytes: e.src_bytes as number,
      type:  String(e.traffic_type ?? 'Normal'),
    }));

  // Stats
  const scores = twin.map(e => e.anomaly_score as number).filter(v => typeof v === 'number');
  const avgScore = scores.length ? (scores.reduce((a,b) => a+b,0)/scores.length).toFixed(3) : '—';
  const maxScore = scores.length ? Math.max(...scores).toFixed(3) : '—';
  const flagged  = twin.filter(e => e.flagged).length;

  return (
    <>
      {twin.length === 0 && (
        <div className="banner banner-warn">
          ⚠ No digital twin events yet. Run:{' '}
          <code style={{ fontFamily:'var(--font-mono)', background:'rgba(0,0,0,0.3)', padding:'1px 6px', borderRadius:4 }}>
            python digital_twin/simulator.py
          </code>
        </div>
      )}

      <div className="metrics-grid" style={{ gridTemplateColumns:'repeat(4, 1fr)' }}>
        <div className="metric-card" style={{'--accent':'var(--teal)'} as React.CSSProperties}>
          <div className="metric-icon">📡</div>
          <div className="metric-value">{twin.length.toLocaleString()}</div>
          <div className="metric-label">Total Events</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--red)'} as React.CSSProperties}>
          <div className="metric-icon">🚨</div>
          <div className="metric-value">{flagged}</div>
          <div className="metric-label">Flagged Attacks</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--orange)'} as React.CSSProperties}>
          <div className="metric-icon">📊</div>
          <div className="metric-value" style={{ fontSize:'1.4rem' }}>{avgScore}</div>
          <div className="metric-label">Avg Anomaly Score</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--purple)'} as React.CSSProperties}>
          <div className="metric-icon">⚠️</div>
          <div className="metric-value" style={{ fontSize:'1.4rem' }}>{maxScore}</div>
          <div className="metric-label">Max Anomaly Score</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">Traffic by Substation</div>
          {subData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={subData} margin={{ top:4, right:10, left:0, bottom:0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="sub" />
                <YAxis />
                <Tooltip contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Legend />
                {allTypes.map(t => (
                  <Bar key={t} dataKey={t} fill={ATTACK_COLORS[t] ?? '#64748b'} stackId="a" opacity={0.85} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          ) : <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No data.</p>}
        </div>

        <div className="card">
          <div className="card-title">Anomaly Score vs Src Bytes</div>
          {scatterData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={{ top:4, right:20, left:0, bottom:0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="bytes" name="Src Bytes" type="number" />
                <YAxis dataKey="score" name="Anomaly Score" />
                <Tooltip cursor={{ strokeDasharray:'3 3' }} contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Scatter data={scatterData} fill="#60a5fa" opacity={0.6} />
              </ScatterChart>
            </ResponsiveContainer>
          ) : <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No score data.</p>}
        </div>
      </div>

      {/* Live feed table */}
      {twin.length > 0 && (
        <div className="card">
          <div className="card-title">Live Traffic Feed (Latest 25 Events)</div>
          <table className="data-table">
            <thead>
              <tr><th>Substation</th><th>Type</th><th>Score</th><th>Flagged</th><th>Severity</th><th>Src Bytes</th><th>Service</th></tr>
            </thead>
            <tbody>
              {twin.slice(-25).reverse().map((e, i) => (
                <tr key={i}>
                  <td>{String(e.substation_id ?? '—')}</td>
                  <td>
                    <span className={`badge ${e.traffic_type === 'Normal' ? 'badge-green' : 'badge-red'}`}>
                      {String(e.traffic_type ?? '—')}
                    </span>
                  </td>
                  <td>{typeof e.anomaly_score === 'number' ? e.anomaly_score.toFixed(3) : '—'}</td>
                  <td>{e.flagged ? '🔴' : '🟢'}</td>
                  <td>{String(e.severity ?? '—')}</td>
                  <td>{String(e.src_bytes ?? '—')}</td>
                  <td>{String(e.service ?? '—')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
