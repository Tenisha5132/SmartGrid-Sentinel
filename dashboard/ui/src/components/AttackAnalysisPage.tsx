// src/components/AttackAnalysisPage.tsx
import {
  PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
} from 'recharts';
import { AppData } from '../App';

interface Props { data: AppData }

const COLORS = ['#34d399','#f87171','#fb923c','#a78bfa','#ec4899','#fbbf24'];

export default function AttackAnalysisPage({ data }: Props) {
  const cm = data.baseline?.final_metrics?.confusion_matrix;
  const classNames = data.baseline?.class_names ?? { '0': 'Normal', '1': 'Attack' };
  const nClasses = Object.keys(classNames).length || 2;

  const typeCounts: Record<string, number> = {};
  const riskByClass: Record<string, number[]> = {};
  for (const e of data.twin) {
    const t = e.true_class ?? 'Unknown';
    typeCounts[t] = (typeCounts[t] ?? 0) + 1;
    if (typeof e.risk === 'number') {
      riskByClass[t] = riskByClass[t] ?? [];
      riskByClass[t].push(e.risk);
    }
  }
  const pieData = Object.entries(typeCounts).map(([name, value]) => ({ name, value }));
  const avgRiskData = Object.entries(riskByClass).map(([name, scores]) => ({
    name,
    avg: +(scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(3),
    max: +(Math.max(...scores)).toFixed(3),
  }));

  return (
    <>
      {data.twin.length === 0 && (
        <div className="banner banner-warn">
          ⚠ No twin_events.json data. Run the Digital Twin simulator first.
        </div>
      )}

      <div className="grid-2 mb-20">
        <div className="card">
          <div className="card-title">True Traffic Class Distribution</div>
          {pieData.length > 0 ? (
            <ResponsiveContainer width="100%" height={280}>
              <PieChart>
                <Pie data={pieData} cx="50%" cy="45%" innerRadius={60} outerRadius={100}
                  dataKey="value" nameKey="name" paddingAngle={2}>
                  {pieData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
                </Pie>
                <Tooltip contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Legend iconType="circle" iconSize={8} />
              </PieChart>
            </ResponsiveContainer>
          ) : <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No data.</p>}
        </div>

        <div className="card">
          <div className="card-title">Risk Score by True Class</div>
          {avgRiskData.length > 0 ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={avgRiskData} layout="vertical" margin={{ top:4, right:20, left:40, bottom:0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" domain={[0, 1]} />
                <YAxis type="category" dataKey="name" tick={{ fontSize:11 }} />
                <Tooltip contentStyle={{ background:'#0f1c35', border:'1px solid #1e3a6e' }} />
                <Legend />
                <Bar dataKey="avg" fill="#60a5fa" name="Avg Risk" opacity={0.85} radius={[0,3,3,0]} />
                <Bar dataKey="max" fill="#f87171" name="Max Risk" opacity={0.65} radius={[0,3,3,0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No risk data.</p>}
        </div>
      </div>

      <div className="card mb-20">
        <div className="card-title">Confusion Matrix — Baseline Model</div>
        {cm ? (
          <div style={{ display:'flex', gap:40, alignItems:'flex-start', padding:'8px 0', overflowX:'auto' }}>
            <div>
              <div style={{ marginBottom:8, fontSize:'0.72rem', color:'var(--text-muted)', textAlign:'center' }}>
                Predicted →
              </div>
              <div style={{ display:'grid', gridTemplateColumns:`auto repeat(${nClasses}, 110px)`, gap:4 }}>
                <div />
                {Object.values(classNames).map(c => (
                  <div key={c} style={{ textAlign:'center', fontSize:'0.72rem', color:'var(--text-secondary)', fontWeight:600, padding:'4px 0' }}>
                    Pred: {c}
                  </div>
                ))}
                {cm.map((row, ri) => [
                  <div key={`lbl-${ri}`} style={{ display:'flex', alignItems:'center', fontSize:'0.72rem', color:'var(--text-secondary)', fontWeight:600, paddingRight:8, whiteSpace:'nowrap' }}>
                    True: {classNames[String(ri)] ?? ri}
                  </div>,
                  ...row.map((val, ci) => {
                    const isCorrect = ri === ci;
                    const maxVal = Math.max(...cm.flat(), 1);
                    const intensity = val / maxVal;
                    return (
                      <div key={`${ri}-${ci}`} style={{
                        background: isCorrect
                          ? `rgba(45,212,191,${0.15 + intensity * 0.55})`
                          : `rgba(248,113,113,${0.1 + intensity * 0.45})`,
                        border: `1px solid ${isCorrect ? 'rgba(45,212,191,0.3)' : 'rgba(248,113,113,0.3)'}`,
                        borderRadius:6, height:72,
                        display:'flex', flexDirection:'column', alignItems:'center', justifyContent:'center',
                      }}>
                        <div style={{ fontSize:'1.15rem', fontWeight:700, fontFamily:'var(--font-mono)', color: isCorrect ? 'var(--teal)' : 'var(--red)' }}>
                          {val.toLocaleString()}
                        </div>
                        <div style={{ fontSize:'0.65rem', color:'var(--text-muted)', marginTop:2 }}>
                          {((val / Math.max(cm.flat().reduce((a,b) => a+b, 0), 1)) * 100).toFixed(1)}%
                        </div>
                      </div>
                    );
                  })
                ])}
              </div>
            </div>

            {data.baseline?.final_metrics && (
              <div style={{ minWidth: 210 }}>
                <div style={{ fontSize:'0.72rem', color:'var(--text-muted)', marginBottom:10, fontWeight:600 }}>
                  REAL METRICS
                </div>
                {[
                  ['Accuracy',  (data.baseline.final_metrics.accuracy * 100).toFixed(2) + '%'],
                  ['F1 (weighted)', (data.baseline.final_metrics.f1_weighted * 100).toFixed(2) + '%'],
                  ['Attack Recall', data.baseline.final_metrics.attack_recall != null ? (data.baseline.final_metrics.attack_recall * 100).toFixed(2) + '%' : '—'],
                  ['PR-AUC', data.baseline.final_metrics.pr_auc != null ? (data.baseline.final_metrics.pr_auc * 100).toFixed(2) + '%' : '—'],
                  ['FPR', data.baseline.final_metrics.fpr != null ? (data.baseline.final_metrics.fpr * 100).toFixed(2) + '%' : '—'],
                  ['Total Samples', data.baseline.final_metrics.n_samples?.toLocaleString()],
                ].map(([label, val]) => (
                  <div key={label} className="node-stat">
                    <span className="node-stat-label">{label}</span>
                    <span className="node-stat-value" style={{ color:'var(--teal)' }}>{val}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : (
          <p style={{ color:'var(--text-muted)', fontSize:'0.82rem' }}>No baseline_metrics.json found. Run train_baseline.py.</p>
        )}
      </div>

      {data.twin.length > 0 && (
        <div className="card">
          <div className="card-title">Flagged &amp; Injected Attack Feed (Latest 20)</div>
          <table className="data-table">
            <thead>
              <tr><th>Tick</th><th>Substation</th><th>True</th><th>Predicted</th><th>Risk</th><th>Threshold</th><th>Flagged</th></tr>
            </thead>
            <tbody>
              {data.twin.filter(e => e.flagged || e.was_injected).slice(-20).reverse().map((e, i) => (
                <tr key={i}>
                  <td>T{String(e.tick).padStart(2, '0')}</td>
                  <td>{e.substation}</td>
                  <td>{e.true_class}</td>
                  <td><span className={`badge ${e.predicted_class === 'Normal' ? 'badge-yellow' : 'badge-red'}`}>{e.predicted_class}</span></td>
                  <td>{e.risk.toFixed(3)}</td>
                  <td>{e.dynamic_threshold.toFixed(3)}</td>
                  <td>{e.flagged ? <span className="badge badge-red">YES</span> : <span className="badge badge-green">NO</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
