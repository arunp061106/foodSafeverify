import { useEffect, useState } from "react";
import {
  CsvValidationResponse,
  fetchExtractionBenchmark,
  fetchLimits,
  validateCsvFile,
} from "../api";

function verdictClass(verdict: string): string {
  if (verdict === "UNSAFE") return "verdict-stamp unsafe";
  if (verdict === "SAFE") return "verdict-stamp safe";
  return "verdict-stamp";
}

export function DatasetAuditPanel({ onAuditUpdated }: { onAuditUpdated: () => void }) {
  const [csvResult, setCsvResult] = useState<CsvValidationResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [limits, setLimits] = useState<
    Array<{
      food_type: string;
      parameter: string;
      limit: number;
      unit: string;
      citation: string;
      is_official_fssai: boolean;
    }>
  >([]);
  const [limitsNotice, setLimitsNotice] = useState("");
  const [benchAcc, setBenchAcc] = useState<Record<string, number | string> | null>(null);

  useEffect(() => {
    fetchLimits()
      .then((res) => {
        setLimits(res.limits);
        setLimitsNotice(res.notice);
      })
      .catch(() => { });
    fetchExtractionBenchmark()
      .then((res) => setBenchAcc(res.accuracy))
      .catch(() => { });
  }, []);

  async function handleCsvUpload(file: File) {
    setBusy(true);
    setError(null);
    try {
      const res = await validateCsvFile(file);
      setCsvResult(res);
      onAuditUpdated();
    } catch (e) {
      setError(e instanceof Error ? e.message : "CSV validation failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* CSV UPLOAD */}
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Batch CSV Upload, Validation &amp; Report Export</h2>
            <div className="section-sub">
              Required columns: <span className="mono">sample_id, food_type, parameter, value, unit</span> (max 5 MB)
            </div>
          </div>
          <a className="btn secondary sm" href="/api/csv/sample" download="sample_upload_valid.csv">
            Download Sample CSV (40 rows)
          </a>
        </div>

        {error && <div className="error-banner" style={{ marginBottom: 14 }}>{error}</div>}

        <div className="card-soft" style={{ marginBottom: 16 }}>
          <input
            type="file"
            accept=".csv"
            disabled={busy}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleCsvUpload(f);
            }}
          />
        </div>

        {csvResult && (
          <div>
            <div
              className="card-soft"
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 12,
                marginBottom: 14,
              }}
            >
              <div className="mono" style={{ fontSize: 12.5 }}>
                Batch <strong>{csvResult.batch_id}</strong> ({csvResult.filename}) · Rows:{" "}
                {csvResult.summary.total_rows} · UNSAFE: {csvResult.summary.unsafe_count} · SAFE:{" "}
                {csvResult.summary.safe_count} · Invalid/Missing:{" "}
                {csvResult.summary.invalid_or_indeterminate_count} · ML Caught (Rule-Missed):{" "}
                {csvResult.summary.rule_missed_ml_flagged_count}
              </div>
              <div style={{ display: "flex", gap: 10 }}>
                <a className="btn sm" href={`/api/csv/download/${csvResult.batch_id}?fmt=csv`} download>
                  Download CSV
                </a>
                <a className="btn secondary sm" href={`/api/csv/download/${csvResult.batch_id}?fmt=json`} download>
                  Download JSON
                </a>
              </div>
            </div>

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Sample ID</th>
                    <th>Food &amp; Parameter</th>
                    <th>Reported</th>
                    <th>Limit</th>
                    <th>Verdict</th>
                    <th>Rules</th>
                    <th>ML Risk &amp; Top SHAP Driver</th>
                  </tr>
                </thead>
                <tbody>
                  {csvResult.records.map((r, idx) => {
                    const d0 = r.shap_top_drivers?.[0];
                    return (
                      <tr key={`${r.sample_id}-${r.parameter}-${idx}`}>
                        <td className="mono" style={{ fontWeight: 600 }}>{r.sample_id}</td>
                        <td>
                          <div>{r.food_type}</div>
                          <div className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                            {r.parameter}
                          </div>
                        </td>
                        <td className="num mono">
                          {r.value === null ? "MISSING" : r.value} {r.unit}
                        </td>
                        <td className="num mono">
                          {r.limit ?? "—"} {r.limit_unit}
                        </td>
                        <td>
                          <span className={verdictClass(r.deterministic_verdict)}>
                            {r.deterministic_verdict}
                          </span>
                        </td>
                        <td>
                          {r.rule_flags.length === 0 ? (
                            <span style={{ color: "var(--ink-muted)" }}>None</span>
                          ) : (
                            r.rule_flags.map((f) => (
                              <span key={f} className="tag-pill warn mono">
                                {f}
                              </span>
                            ))
                          )}
                        </td>
                        <td>
                          <div className="num mono">
                            {(r.ml_risk_score * 100).toFixed(1)}%{" "}
                            {r.ml_flagged ? <span className="tag-pill">ML FLAG</span> : null}
                          </div>
                          {d0 && (
                            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                              {d0.label} ({d0.shap_impact >= 0 ? "+" : ""}
                              {d0.shap_impact.toFixed(3)})
                            </div>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* EXTRACTION BENCHMARK */}
      {benchAcc && (
        <section className="card">
          <div className="section-head">
            <div>
              <h2>Extraction Accuracy Benchmark (24 Synthetic Reports)</h2>
              <div className="section-sub">{String(benchAcc.note)}</div>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Reports</th>
                  <th>Records</th>
                  <th>Sample ID</th>
                  <th>Food Matrix</th>
                  <th>Parameter</th>
                  <th>Value</th>
                  <th>Unit</th>
                  <th>Limit</th>
                  <th>Overall</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="num mono">{String(benchAcc.reports_tested)}</td>
                  <td className="num mono">{String(benchAcc.records_tested)}</td>
                  <td className="num mono">{(Number(benchAcc.sample_id_accuracy) * 100).toFixed(1)}%</td>
                  <td className="num mono">{(Number(benchAcc.food_type_accuracy) * 100).toFixed(1)}%</td>
                  <td className="num mono">{(Number(benchAcc.parameter_accuracy) * 100).toFixed(1)}%</td>
                  <td className="num mono">{(Number(benchAcc.value_accuracy) * 100).toFixed(1)}%</td>
                  <td className="num mono">{(Number(benchAcc.unit_accuracy) * 100).toFixed(1)}%</td>
                  <td className="num mono">{(Number(benchAcc.limit_accuracy) * 100).toFixed(1)}%</td>
                  <td className="num mono" style={{ fontWeight: 800, color: "#4330D8" }}>
                    {(Number(benchAcc.overall_field_accuracy) * 100).toFixed(1)}%
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* REFERENCE LIMITS */}
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Reference Regulatory Limits</h2>
            <div className="section-sub">{limitsNotice}</div>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Food Matrix</th>
                <th>Parameter</th>
                <th>Limit</th>
                <th>Unit</th>
                <th>Citation / Provenance</th>
              </tr>
            </thead>
            <tbody>
              {limits.map((l) => (
                <tr key={`${l.food_type}-${l.parameter}`}>
                  <td style={{ fontWeight: 600 }}>{l.food_type}</td>
                  <td className="mono">{l.parameter}</td>
                  <td className="num mono">{l.limit}</td>
                  <td className="mono">{l.unit}</td>
                  <td>
                    {l.is_official_fssai ? (
                      <span>{l.citation}</span>
                    ) : (
                      <span className="tag-pill mono">illustrative</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
