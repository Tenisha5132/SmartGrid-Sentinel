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
              <span className="node-stat-label">Attack Recall</span>
              <span className="node-stat-value" style={{ color:'var(--orange)' }}>
                {node.attack_recall != null ? (node.attack_recall * 100).toFixed(2) + '%' : '—'}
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
              <tr><th>Node ID</th><th>Location</th><th>Type</th><th>Status</th><th>Accuracy</th><th>F1</th><th>Atk Recall</th><th>Last Seen</th></tr>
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
                  <td>{n.attack_recall != null ? (n.attack_recall*100).toFixed(2)+'%' : '—'}</td>
                  <td style={{ fontSize:'0.72rem' }}>{n.last_seen?.slice(0,19) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="card" style={{ marginTop:20 }}>
        <div className="card-title">FL Architecture & Digital Twins</div>
        <div style={{ display:'flex', alignItems:'center', justifyContent:'center', gap:40, padding:'24px 0', flexWrap:'wrap' }}>
          {nodes.map((node, i) => (
            <div key={node.id} style={{ textAlign:'center', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              <div style={{
                width:110, height:110, borderRadius:'12px',
                border: `2px solid ${node.status === 'online' ? 'var(--teal)' : 'var(--red)'}`,
                boxShadow: node.status === 'online' ? '0 0 15px rgba(45,212,191,0.2)' : '0 0 15px rgba(248,113,113,0.2)',
                margin:'0 auto 12px', overflow:'hidden', position: 'relative'
              }}>
                <img 
                  src={`/images/substation_${i + 1}.png`} 
                  alt={node.id}
                  style={{ width:'100%', height:'100%', objectFit:'cover', filter: node.status === 'offline' ? 'grayscale(80%)' : 'none' }}
                />
                <div style={{
                  position: 'absolute', bottom: 4, right: 4, 
                  background: 'rgba(0,0,0,0.7)', padding: '2px 6px', 
                  borderRadius: 4, fontSize: '0.6rem', color: node.status === 'online' ? 'var(--teal)' : 'var(--red)'
                }}>
                  {node.status.toUpperCase()}
                </div>
              </div>
              <div style={{ fontSize:'0.85rem', fontWeight:600, color:'var(--text-primary)' }}>{node.id}</div>
              <div style={{ fontSize:'0.7rem', color:'var(--text-muted)' }}>{node.location}</div>
              <div style={{ fontSize:'0.7rem', color:'var(--teal)', marginTop:6, background: 'var(--teal-dim)', padding: '2px 8px', borderRadius: 10 }}>
                {node.accuracy != null ? '↑ FL Sync: ' + (node.accuracy*100).toFixed(1)+'%' : '↑ connecting...'}
              </div>
            </div>
          ))}

          {/* Central Server */}
          <div style={{ textAlign:'center', marginLeft: 20 }}>
            <div style={{
              width:140, height:140, borderRadius:'16px',
              border:'2px solid var(--blue)',
              boxShadow: '0 0 25px rgba(96,165,250,0.3)',
              margin:'0 auto 12px', overflow:'hidden'
            }}>
               <img 
                  src="/images/fl_server.png" 
                  alt="FL Server"
                  style={{ width:'100%', height:'100%', objectFit:'cover' }}
                />
            </div>
            <div style={{ fontSize:'0.9rem', fontWeight:700, color:'var(--blue)' }}>Central FL Server</div>
            <div style={{ fontSize:'0.75rem', color:'var(--text-muted)' }}>127.0.0.1:8080</div>
            <div style={{ fontSize:'0.75rem', color:'var(--text-primary)', marginTop:6, background: 'var(--blue-dim)', padding: '4px 10px', borderRadius: 12 }}>
              {flRounds} rounds aggregated
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
