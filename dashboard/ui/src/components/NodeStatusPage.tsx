// src/components/NodeStatusPage.tsx
import { AppData } from '../App';

interface Props { data: AppData }

export default function NodeStatusPage({ data }: Props) {
  const nodes = data.nodes?.nodes ?? [];
  const flRounds = data.nodes?.fl_rounds_done ?? 0;

  return (
    <>
      <div className="metrics-grid" style={{ gridTemplateColumns:'repeat(3, 1fr)', marginBottom:24 }}>
        <div className="metric-card" style={{'--accent':'var(--green)'} as React.CSSProperties}>
          <div className="metric-icon">🟢</div>
          <div className="metric-value">{nodes.filter(n => n.status === 'online').length}</div>
          <div className="metric-label">Nodes Online</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--red)'} as React.CSSProperties}>
          <div className="metric-icon">🔴</div>
          <div className="metric-value">{nodes.filter(n => n.status === 'offline').length}</div>
          <div className="metric-label">Nodes Offline</div>
        </div>
        <div className="metric-card" style={{'--accent':'var(--purple)'} as React.CSSProperties}>
          <div className="metric-icon">🔄</div>
          <div className="metric-value">{flRounds}</div>
          <div className="metric-label">FL Rounds (from logs)</div>
        </div>
      </div>

      <div className="grid-3" style={{ marginBottom:24 }}>
        {nodes.map(node => (
          <div className="node-card" key={node.id}>
            <div className="node-card-header">
              <span className="node-id">{node.id}</span>
              <span className={`badge ${node.status === 'online' ? 'badge-green' : node.status === 'offline' ? 'badge-red' : 'badge-yellow'}`}>
                <span className={`pulse-dot ${node.status === 'online' ? '' : node.status === 'offline' ? 'red' : 'yellow'}`} />
                {node.status.toUpperCase()}
              </span>
            </div>

            <div className="node-stat">
              <span className="node-stat-label">Location</span>
              <span className="node-stat-value" style={{ fontFamily:'var(--font-sans)', fontSize:'0.82rem' }}>{node.location}</span>
            </div>
            <div className="node-stat">
              <span className="node-stat-label">Type</span>
              <span className="node-stat-value" style={{ fontFamily:'var(--font-sans)', fontSize:'0.82rem' }}>{node.type}</span>
            </div>
            <div className="node-stat">
              <span className="node-stat-label">Local Accuracy</span>
              <span className="node-stat-value" style={{ color:'var(--teal)' }}>
                {node.accuracy != null ? (node.accuracy * 100).toFixed(2) + '%' : '—'}
              </span>
            </div>
            <div className="node-stat">
              <span className="node-stat-label">Local F1</span>
              <span className="node-stat-value">
                {node.f1 != null ? (node.f1 * 100).toFixed(2) + '%' : '—'}
              </span>
            </div>
            <div className="node-stat">
              <span className="node-stat-label">Last Seen</span>
              <span className="node-stat-value" style={{ fontSize:'0.7rem' }}>
                {node.last_seen?.slice(0,19) ?? '—'}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Node summary table */}
      {nodes.length > 0 && (
        <div className="card">
          <div className="card-title">Node Summary (Parsed from logs/client_*.log)</div>
          <table className="data-table">
            <thead>
              <tr><th>Node ID</th><th>Location</th><th>Type</th><th>Status</th><th>Accuracy</th><th>F1</th><th>Last Seen</th></tr>
            </thead>
            <tbody>
              {nodes.map(n => (
                <tr key={n.id}>
                  <td style={{ color:'var(--teal)', fontWeight:600 }}>{n.id}</td>
                  <td>{n.location}</td>
                  <td>{n.type}</td>
                  <td>
                    <span className={`badge ${n.status === 'online' ? 'badge-green' : n.status === 'offline' ? 'badge-red' : 'badge-yellow'}`}>
                      {n.status}
                    </span>
                  </td>
                  <td style={{ color:'var(--teal)' }}>{n.accuracy != null ? (n.accuracy*100).toFixed(2)+'%' : '—'}</td>
                  <td>{n.f1 != null ? (n.f1*100).toFixed(2)+'%' : '—'}</td>
                  <td style={{ fontSize:'0.72rem' }}>{n.last_seen?.slice(0,19) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="card" style={{ marginTop:20 }}>
        <div className="card-title">FL Architecture</div>
        <div style={{ display:'flex', alignItems:'center', justifyContent:'center', gap:32, padding:'24px 0' }}>
          {nodes.map(node => (
            <div key={node.id} style={{ textAlign:'center' }}>
              <div style={{
                width:64, height:64, borderRadius:'50%',
                background: node.status === 'online' ? 'var(--teal-dim)' : 'var(--red-dim)',
                border: `2px solid ${node.status === 'online' ? 'var(--teal)' : 'var(--red)'}`,
                display:'flex', alignItems:'center', justifyContent:'center',
                margin:'0 auto 8px', fontSize:'1.5rem',
              }}>📡</div>
              <div style={{ fontSize:'0.78rem', fontWeight:600, color:'var(--text-primary)' }}>{node.id}</div>
              <div style={{ fontSize:'0.68rem', color:'var(--text-muted)' }}>{node.location}</div>
              {/* connector line hint */}
              <div style={{ fontSize:'0.65rem', color:'var(--teal)', marginTop:4 }}>
                {node.accuracy != null ? '↑ ' + (node.accuracy*100).toFixed(1)+'%' : '↑ training'}
              </div>
            </div>
          ))}
          <div style={{ textAlign:'center' }}>
            <div style={{
              width:72, height:72, borderRadius:12,
              background:'var(--blue-dim)', border:'2px solid var(--blue)',
              display:'flex', alignItems:'center', justifyContent:'center',
              margin:'0 auto 8px', fontSize:'1.6rem',
            }}>🖧</div>
            <div style={{ fontSize:'0.78rem', fontWeight:600, color:'var(--blue)' }}>FL Server</div>
            <div style={{ fontSize:'0.68rem', color:'var(--text-muted)' }}>127.0.0.1:8080</div>
            <div style={{ fontSize:'0.65rem', color:'var(--text-muted)', marginTop:4 }}>
              {flRounds} rounds done
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
