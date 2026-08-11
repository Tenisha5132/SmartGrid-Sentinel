// src/components/FLTrainingPage.tsx
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, LineChart, Line,
} from 'recharts';
import { AppData } from '../App';

interface Props { data: AppData }

export default function FLTrainingPage({ data }: Props) {
  const rounds = data.fl?.rounds ?? [];
  const baseline = data.baseline?.final_metrics;

  const chartData = rounds.map(r => ({
    round:    r.round,
    accuracy: +(r.accuracy * 100).toFixed(3),
    f1:       +(r.f1 * 100).toFixed(3),
  }));

  const bestAcc = rounds.length ? Math.max(...rounds.map(r => r.accuracy)) : null;
  const bestF1  = rounds.length ? Math.max(...rounds.map(r => r.f1)) : null;

  const compData = [
    {
      name: 'Baseline',
      accuracy: baseline ? +(baseline.accuracy * 100).toFixed(2) : 0,
      f1:       baseline ? +(baseline.f1_weighted * 100).toFixed(2) : 0,
      privacy:  0,
    },
    {
      name: 'FL + DT (Ours)',
      accuracy: bestAcc ? +(bestAcc * 100).toFixed(2) : 0,
      f1:       bestF1  ? +(bestF1 * 100).toFixed(2) : 0,
      privacy:  100,
    },
  ];

  const history = data.baseline?.history;
  const lossData = history?.train_loss?.map((v, i) => ({
    epoch:    i + 1,
    trainLoss: +v.toFixed(4),
    valLoss:   +(history.val_loss?.[i] ?? 0).toFixed(4),
  })) ?? [];

  return (
    <>
      <div className="metrics-grid" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
        <div className="metric-card" style={{'--accent': 'var(--teal)'} as React.CSSProperties}>
          <div className="metric-icon">🏆</div>
          <div className="metric-value">{bestAcc ? (bestAcc*100).toFixed(3)+'%' : '—'}</div>
          <div className="metric-label">Best Accuracy</div>
        </div>
        <div className="metric-card" style={{'--accent': 'var(--blue)'} as React.CSSProperties}>
          <div className="metric-icon">📈</div>
          <div className="metric-value">{bestF1 ? (bestF1*100).toFixed(3)+'%' : '—'}</div>
          <div className="metric-label">Best F1 Score</div>
        </div>
        <div className="metric-card" style={{'--accent': 'var(--purple)'} as React.CSSProperties}>
          <div className="metric-icon">🔄</div>
          <div className="metric-value">{rounds.length}</div>
          <div className="metric-label">Rounds Completed</div>
        </div>
      </div>

      <div className="card mb-20">
        <div className="card-title">Accuracy &amp; F1 Per FL Round (Real Data)</div>
        {chartData.length > 0 ? (
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={chartData} margin={{ top:4, right:10, left:0, bottom:0 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="round" />
              <YAxis domain={[95, 100]} tickFormatter={v => v+'%'} />
              <Tooltip formatter={(v: number) => v.toFixed(3)+'%'} contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
              <Legend />
              <Bar dataKey="accuracy" fill="#2dd4bf" name="Accuracy" opacity={0.85} radius={[3,3,0,0]} />
              <Bar dataKey="f1"       fill="#60a5fa" name="F1 Score" opacity={0.85} radius={[3,3,0,0]} />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No FL rounds yet.</p>
        )}
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">FL vs Centralised (Real Numbers)</div>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={compData} margin={{ top:4, right:10, left:0, bottom:0 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" tick={{ fontSize:11 }} />
              <YAxis domain={[0, 105]} tickFormatter={v => v+'%'} />
              <Tooltip formatter={(v: number) => v.toFixed(2)+'%'} contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
              <Legend />
              <Bar dataKey="accuracy" fill="#f87171" name="Accuracy"      opacity={0.85} radius={[3,3,0,0]} />
              <Bar dataKey="f1"       fill="#2dd4bf" name="F1 Score"      opacity={0.85} radius={[3,3,0,0]} />
              <Bar dataKey="privacy"  fill="#34d399" name="Privacy Score" opacity={0.85} radius={[3,3,0,0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card">
          <div className="card-title">Baseline Training Loss</div>
          {lossData.length > 0 ? (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={lossData} margin={{ top:4, right:10, left:0, bottom:0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="epoch" />
                <YAxis />
                <Tooltip contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Legend />
                <Line type="monotone" dataKey="trainLoss" stroke="#fb923c" strokeWidth={2} name="Train Loss" />
                <Line type="monotone" dataKey="valLoss"   stroke="#a78bfa" strokeWidth={2} strokeDasharray="4 2" name="Val Loss" />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>Run train_baseline.py first.</p>
          )}
        </div>
      </div>

      {rounds.length > 0 && (
        <div className="card">
          <div className="card-title">All Rounds — Raw Values</div>
          <table className="data-table">
            <thead><tr><th>Round</th><th>Accuracy</th><th>F1</th><th>Clients</th><th>Timestamp</th></tr></thead>
            <tbody>
              {rounds.map(r => (
                <tr key={r.round}>
                  <td>{r.round}</td>
                  <td style={{ color:'var(--teal)', fontWeight:600 }}>{(r.accuracy*100).toFixed(4)}%</td>
                  <td>{(r.f1*100).toFixed(4)}%</td>
                  <td>{r.clients}</td>
                  <td style={{ fontSize:'0.72rem' }}>{r.timestamp?.slice(0,19)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
