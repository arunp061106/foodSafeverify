import { AuditLogRow } from "../api";

function verdictClass(verdict: string): string {
  if (verdict === "UNSAFE") return "verdict-stamp unsafe";
  if (verdict === "SAFE") return "verdict-stamp safe";
  return "verdict-stamp";
}

export function AuditLogTable({
  logs,
  onRefresh,
}: {
  logs: AuditLogRow[];
  onRefresh: () => void;
}) {
  return (
    <section className="card">
      <div className="section-head">
        <div>
          <h2>Persistent Verification Audit Log</h2>
          <div className="section-sub">
            Every extraction, human review, deterministic verdict, ML score, and CSV batch check stored in PostgreSQL/SQLite.
          </div>
        </div>
        <button type="button" className="btn secondary sm" onClick={onRefresh}>
          Refresh Audit Log
        </button>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Timestamp (UTC)</th>
              <th>Session</th>
              <th>Stage</th>
              <th>Sample ID</th>
              <th>Actor</th>
              <th>Verdict</th>
              <th>ML Risk</th>
              <th>Flags</th>
            </tr>
          </thead>
          <tbody>
            {logs.length === 0 ? (
              <tr>
                <td colSpan={9} style={{ color: "var(--ink-muted)" }}>
                  No verification events logged yet. Run a report review or CSV validation to record entries.
                </td>
              </tr>
            ) : (
              logs.map((row) => (
                <tr key={row.id}>
                  <td className="num mono">#{row.id}</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {row.created_at.replace("T", " ").slice(0, 19)}
                  </td>
                  <td className="mono">{row.session_id}</td>
                  <td className="mono">{row.stage}</td>
                  <td className="mono" style={{ fontWeight: 600 }}>{row.sample_id}</td>
                  <td>{row.actor}</td>
                  <td>
                    <span className={verdictClass(row.verdict)}>{row.verdict}</span>
                  </td>
                  <td className="num mono">
                    {row.ml_risk_score === null ? "—" : `${(row.ml_risk_score * 100).toFixed(1)}%`}
                  </td>
                  <td>
                    {row.rule_flags.length === 0 ? (
                      <span style={{ color: "var(--ink-muted)" }}>—</span>
                    ) : (
                      row.rule_flags.map((f) => (
                        <span key={f} className="tag-pill warn mono">
                          {f}
                        </span>
                      ))
                    )}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
