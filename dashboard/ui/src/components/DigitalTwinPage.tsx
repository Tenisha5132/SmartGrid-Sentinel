// src/components/DigitalTwinPage.tsx
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, LineChart, Line, ReferenceLine,
} from 'recharts';
import { AppData } from '../App';

interface Props { data: AppData }

const CLASS_COLORS: Record<string, string> = {
  Normal: '#34d399', Attack: '#f87171', FDIA: '#fb923c', Scaling: '#a78bfa', Replay: '#ec4899',
};

export default function DigitalTwinPage({ data }: Props) {
  const twin = data.twin;
  const ara = data.ara;

  const subMap: Record<string, Record<string, number | string>> = {};
  const tickMap: Record<number, { maxRisk: number; avgRisk: number; count: number; thr: number }> = {};

  for (const e of twin) {
    const sub = e.substation ?? 'Unknown';
    const cls = e.predicted_class ?? 'Unknown';
    if (!subMap[sub]) subMap[sub] = { sub };
    subMap[sub][cls] = ((subMap[sub][cls] as number) ?? 0) + 1;

    const t = e.tick;
    if (!tickMap[t]) tickMap[t] = { maxRisk: e.risk, avgRisk: e.risk, count: 1, thr: e.dynamic_threshold };
    else {
      tickMap[t].maxRisk = Math.max(tickMap[t].maxRisk, e.risk);
      tickMap[t].avgRisk += e.risk;
      tickMap[t].count += 1;
    }
  }

  const subData = Object.values(subMap);
  const allClasses = [...new Set(twin.map(e => e.predicted_class ?? 'Unknown'))];
  const timelineData = Object.keys(tickMap)
    .map(Number)
    .sort((a, b) => a - b)
    .map(t => ({
      tick: `T${t}`,
      maxRisk: +tickMap[t].maxRisk.toFixed(4),
      avgRisk: +(tickMap[t].avgRisk / tickMap[t].count).toFixed(4),
      thr: +tickMap[t].thr.toFixed(4),
    }));

  const risks = twin.map(e => e.risk).filter(v => typeof v === 'number');
  const avgRisk = risks.length ? (risks.reduce((a, b) => a + b, 0) / risks.length).toFixed(3) : '—';
  const maxRisk = risks.length ? Math.max(...risks).toFixed(3) : '—';
  const flagged = twin.filter(e => e.flagged).length;
  const calThr = twin.length ? twin[0].dynamic_threshold : 0.5;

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
          <div className="metric-label">Held-Out Flows</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--red)'} as React.CSSProperties}>
          <div className="metric-icon">🚨</div>
          <div className="metric-value">{flagged}</div>
          <div className="metric-label">Flagged Flows</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--orange)'} as React.CSSProperties}>
          <div className="metric-icon">📊</div>
          <div className="metric-value" style={{ fontSize:'1.4rem' }}>{avgRisk}</div>
          <div className="metric-label">Avg Risk Score</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--purple)'} as React.CSSProperties}>
          <div className="metric-icon">🛡️</div>
          <div className="metric-value" style={{ fontSize:'1.4rem' }}>{ara.filter(a => a.to_state === 'isolated').length}</div>
          <div className="metric-label">ARA Isolations</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">Predictions by Substation</div>
          {subData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={subData} margin={{ top:4, right:10, left:0, bottom:0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="sub" />
                <YAxis />
                <Tooltip contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Legend />
                {allClasses.map(c => (
                  <Bar key={c} dataKey={c} fill={CLASS_COLORS[c] ?? '#64748b'} stackId="a" opacity={0.85} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          ) : <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No data.</p>}
        </div>

        <div className="card">
          <div className="card-title">Tick Risk Timeline vs Calibrated Threshold</div>
          {timelineData.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={timelineData} margin={{ top:4, right:20, left:0, bottom:0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="tick" />
                <YAxis domain={[0, 1]} />
                <Tooltip contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Legend />
                <ReferenceLine y={calThr} stroke="#f87171" strokeDasharray="4 4" label="Threshold" />
                <Line type="monotone" dataKey="maxRisk" stroke="#fb923c" strokeWidth={2} name="Max Risk" dot={false} />
                <Line type="monotone" dataKey="avgRisk" stroke="#60a5fa" strokeWidth={2} name="Avg Risk" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          ) : <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No timeline data.</p>}
        </div>
      </div>

      <div className="card mb-20">
        <div className="card-title">Autonomous Response Agent (ARA) Actions &amp; MITRE ICS Mapping</div>
        {ara.length > 0 ? (
          <table className="data-table">
            <thead>
              <tr><th>Tick</th><th>Substation</th><th>Transition</th><th>Reason</th><th>MITRE ATT&amp;CK for ICS</th><th>True Attack?</th></tr>
            </thead>
            <tbody>
              {ara.map((a, i) => (
                <tr key={i}>
                  <td>T{String(a.tick).padStart(2, '0')}</td>
                  <td>{a.substation}</td>
                  <td>
                    <span className={`badge ${a.to_state === 'isolated' ? 'badge-red' : a.to_state === 'monitor' ? 'badge-yellow' : 'badge-green'}`}>
                      {a.from_state} → {a.to_state}
                    </span>
                  </td>
                  <td style={{ fontFamily:'var(--font-sans)', fontSize:'0.75rem' }}>{a.reason}</td>
                  <td style={{ fontFamily:'var(--font-sans)', fontSize:'0.72rem' }}>{a.mitre_ics?.technique ?? '—'}</td>
                  <td>{a.was_attack_tick ? '🔴 YES' : '⚪ Normal'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No ARA actions yet. Run `python ara/agent.py`.</p>
        )}
      </div>

      {twin.length > 0 && (
        <div className="card">
          <div className="card-title">Live Twin Telemetry Feed (Latest 25 Flows)</div>
          <table className="data-table">
            <thead>
              <tr><th>Tick</th><th>Substation</th><th>True</th><th>Predicted</th><th>Risk</th><th>Peak Branch (pu)</th><th>Flagged</th></tr>
            </thead>
            <tbody>
              {twin.slice(-25).reverse().map((e, i) => (
                <tr key={i}>
                  <td>T{String(e.tick).padStart(2, '0')}</td>
                  <td>{e.substation}</td>
                  <td>{e.true_class}</td>
                  <td>
                    <span className={`badge ${e.predicted_class === 'Normal' ? 'badge-green' : 'badge-red'}`}>
                      {e.predicted_class}
                    </span>
                  </td>
                  <td>{e.risk.toFixed(3)}</td>
                  <td>{e.peak_branch_pu != null ? e.peak_branch_pu.toFixed(3) : '—'}</td>
                  <td>{e.flagged ? '🔴' : '🟢'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
