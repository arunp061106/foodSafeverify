import type { OverviewResponse } from "../api";

function verdictClass(verdict: string): string {
  if (verdict === "UNSAFE") return "verdict-stamp unsafe";
  if (verdict === "SAFE") return "verdict-stamp safe";
  return "verdict-stamp";
}

const ERROR_EXPLANATIONS: Record<string, { label: string; meaning: string }> = {
  decimal_shift: {
    label: "Misplaced decimal point (decimal_shift)",
    meaning: "e.g., 42.0 typed as 4.2 (10x smaller) or 420.0",
  },
  wrong_unit: {
    label: "Wrong unit (wrong_unit)",
    meaning: "e.g., mg/kg vs ug/kg (1,000x unit mismatch)",
  },
  negative_value: {
    label: "Negative number (negative_value)",
    meaning: "Impossible minus sign in front of reading",
  },
  duplicate: {
    label: "Duplicate row (duplicate)",
    meaning: "Same sample tested twice with conflicting numbers",
  },
  missing_value: {
    label: "Blank / missing value (missing_value)",
    meaning: "Reading left blank or unreadable",
  },
};

export function FlipCaseStudy({ data }: { data: OverviewResponse }) {
  const { flagship_example: ex, verdict_impact: impact, model_metrics: mm } = data;
  const maxU2S = Math.max(...impact.by_error_type.map((r) => r.unsafe_to_safe_flips), 1);
  const maxShap = Math.max(...mm.global_shap_importance.map((g) => g.mean_abs_shap), 0.01);

  const totalU2S = impact.totals.total_unsafe_to_safe_flips || 0;
  const rulesU2S = impact.by_error_type.reduce((acc, r) => acc + r.unsafe_to_safe_caught_by_rules, 0);
  const mlU2S = impact.by_error_type.reduce((acc, r) => acc + r.unsafe_to_safe_caught_by_ml_only, 0);
  const missedU2S = Math.max(0, totalU2S - rulesU2S - mlU2S);

  const circum = 2 * Math.PI * 52;
  const rulesArc = totalU2S ? (rulesU2S / totalU2S) * circum : 0;
  const mlArc = totalU2S ? (mlU2S / totalU2S) * circum : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* PLAIN-ENGLISH CASE STUDY */}
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Real Example: How One Misplaced Decimal Makes Unsafe Food Look Safe</h2>
            <div className="section-sub">
              Sample <span className="mono">{ex.sample_id}</span> ({ex.food_type}) · {ex.parameter} · Official FSSAI Limit:{" "}
              <span className="mono">
                {ex.before_error.limit} {ex.before_error.unit}
              </span>
            </div>
          </div>
          <span className="tag-pill">Synthetic Benchmark Example</span>
        </div>

        <div className="grid-2">
          <div className="card-soft" style={{ borderColor: "#FCA5A5", background: "#FFF8F8" }}>
            <div className="field-label" style={{ color: "#991B1B" }}>
              Actual Lab Measurement (Before Typo)
            </div>
            <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: 10 }}>
              <div style={{ fontSize: 30, fontWeight: 800 }} className="num">
                {ex.before_error.value.toFixed(1)} {ex.before_error.unit}
              </div>
              <span className={verdictClass(ex.before_error.verdict)}>{ex.before_error.verdict}</span>
            </div>
            <div className="gauge-track" style={{ marginTop: 12, marginBottom: 8 }}>
              <div className="gauge-fill" style={{ width: "92%", background: "#EF4444" }} />
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>
              Above the {ex.before_error.limit} {ex.before_error.unit} limit ({ex.citation})
            </div>
          </div>

          <div className="card-soft" style={{ borderColor: "#6EE7B7", background: "#F2FDF9" }}>
            <div className="field-label" style={{ color: "#065F46" }}>
              After Misplaced Decimal Point (42.0 typed as 4.2)
            </div>
            <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: 10 }}>
              <div style={{ fontSize: 30, fontWeight: 800 }} className="num">
                {ex.after_error.value.toFixed(1)} {ex.after_error.unit}
              </div>
              <span className={verdictClass(ex.after_error.verdict)}>{ex.after_error.verdict}</span>
            </div>
            <div className="gauge-track" style={{ marginTop: 12, marginBottom: 8 }}>
              <div className="gauge-fill" style={{ width: "14%", background: "#10B981" }} />
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>
              Basic rule checks missed it (<strong>0 flags</strong>), but our AI anomaly detector flagged it at{" "}
              <strong className="mono">{(ex.ml_risk_score * 100).toFixed(0)}% risk</strong> because other toxins in this
              same sample were high.
            </div>
          </div>
        </div>
      </section>

      {/* VERDICT IMPACT ACROSS 5,000 SYNTHETIC RECORDS */}
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Which Errors Flip UNSAFE Samples to SAFE? (5,000-Row Synthetic Study)</h2>
            <div className="section-sub">
              Tested across 5 regulated food types (Spices, Liquid Milk, Apple Juice, Wheat, Marine Fish) so detection is
              proven across multiple matrices.
            </div>
          </div>
        </div>

        <div className="review-split" style={{ marginBottom: 20 }}>
          <div className="card-soft">
            <div className="field-label">UNSAFE &rarr; SAFE Flips by Error Type</div>
            <svg viewBox="0 0 640 215" width="100%" role="img" aria-label="UNSAFE to SAFE flips chart">
              <defs>
                <linearGradient id="rulesGrad" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#5B46F6" />
                  <stop offset="100%" stopColor="#7C3AED" />
                </linearGradient>
                <linearGradient id="mlGrad" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#0EA5E9" />
                  <stop offset="100%" stopColor="#06B6D4" />
                </linearGradient>
              </defs>
              {impact.by_error_type.map((row, idx) => {
                const y = 14 + idx * 36;
                const barMax = 300;
                const rW = (row.unsafe_to_safe_caught_by_rules / maxU2S) * barMax;
                const mW = (row.unsafe_to_safe_caught_by_ml_only / maxU2S) * barMax;
                const miss = Math.max(
                  0,
                  row.unsafe_to_safe_flips - row.unsafe_to_safe_caught_by_rules - row.unsafe_to_safe_caught_by_ml_only
                );
                const missW = (miss / maxU2S) * barMax;
                const shortLabel =
                  row.error_type === "decimal_shift"
                    ? "Misplaced decimal"
                    : row.error_type === "wrong_unit"
                    ? "Wrong unit"
                    : row.error_type === "negative_value"
                    ? "Negative value"
                    : row.error_type === "duplicate"
                    ? "Duplicate entry"
                    : "Blank / missing";
                return (
                  <g key={row.error_type}>
                    <text x="4" y={y + 17} fontSize="12.5" fontWeight="600" fill="#171A2B">
                      {shortLabel}
                    </text>
                    <rect x="145" y={y + 3} width={barMax} height="20" rx="6" fill="#E8ECF8" />
                    <rect x="145" y={y + 3} width={rW} height="20" rx="6" fill="url(#rulesGrad)" />
                    <rect x={145 + rW} y={y + 3} width={mW} height="20" rx="4" fill="url(#mlGrad)" />
                    <rect x={145 + rW + mW} y={y + 3} width={missW} height="20" rx="4" fill="#F59E0B" />
                    <text x={456} y={y + 17} fontSize="12" fontWeight="700" fill="#171A2B">
                      {row.unsafe_to_safe_flips} flips ({row.unsafe_to_safe_caught_by_rules} Rules /{" "}
                      {row.unsafe_to_safe_caught_by_ml_only} AI)
                    </text>
                  </g>
                );
              })}
              <g transform="translate(145, 204)">
                <rect x="0" y="-10" width="12" height="12" rx="3" fill="url(#rulesGrad)" />
                <text x="18" y="0" fontSize="11.5" fill="#4E5673">Caught by Rules</text>
                <rect x="128" y="-10" width="12" height="12" rx="3" fill="url(#mlGrad)" />
                <text x="146" y="0" fontSize="11.5" fill="#4E5673">Caught by AI Only</text>
                <rect x="268" y="-10" width="12" height="12" rx="3" fill="#F59E0B" />
                <text x="286" y="0" fontSize="11.5" fill="#4E5673">Missed</text>
              </g>
            </svg>
          </div>

          <div
            className="card-soft"
            style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}
          >
            <div className="field-label" style={{ alignSelf: "flex-start" }}>
              Total UNSAFE &rarr; SAFE Flips Caught
            </div>
            <svg width="160" height="160" viewBox="0 0 140 140" aria-label="Detection breakdown ring">
              <circle cx="70" cy="70" r="52" fill="none" stroke="#F59E0B" strokeWidth="16" />
              <circle
                cx="70"
                cy="70"
                r="52"
                fill="none"
                stroke="#5B46F6"
                strokeWidth="16"
                strokeDasharray={`${rulesArc} ${circum}`}
                transform="rotate(-90 70 70)"
              />
              <circle
                cx="70"
                cy="70"
                r="52"
                fill="none"
                stroke="#0EA5E9"
                strokeWidth="16"
                strokeDasharray={`${mlArc} ${circum}`}
                strokeDashoffset={-rulesArc}
                transform="rotate(-90 70 70)"
              />
              <text x="70" y="66" textAnchor="middle" fontSize="22" fontWeight="800" fill="#171A2B">
                {totalU2S}
              </text>
              <text x="70" y="84" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="#4E5673">
                Dangerous Flips
              </text>
            </svg>
            <div style={{ fontSize: 12.5, textAlign: "center", color: "var(--ink-secondary)", marginTop: 8 }}>
              <strong>{rulesU2S}</strong> caught by Rules · <strong>{mlU2S}</strong> caught by AI ·{" "}
              <strong>{missedU2S}</strong> missed
            </div>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Error Type &amp; Plain Meaning</th>
                <th>Total Injected</th>
                <th>UNSAFE &rarr; SAFE</th>
                <th>SAFE &rarr; UNSAFE</th>
                <th>Blank / Indeterminate</th>
                <th>Caught: Rules</th>
                <th>Caught: AI Only</th>
                <th>Missed</th>
              </tr>
            </thead>
            <tbody>
              {impact.by_error_type.map((r) => {
                const info = ERROR_EXPLANATIONS[r.error_type];
                return (
                  <tr key={r.error_type}>
                    <td>
                      <div style={{ fontWeight: 700 }}>{info?.label ?? r.error_type}</div>
                      {info && (
                        <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>{info.meaning}</div>
                      )}
                    </td>
                    <td className="num mono">{r.total_errors}</td>
                    <td className="num mono" style={{ fontWeight: 700, color: "#B91C1C" }}>
                      {r.unsafe_to_safe_flips}
                    </td>
                    <td className="num mono">{r.safe_to_unsafe_flips}</td>
                    <td className="num mono">{r.to_indeterminate}</td>
                    <td className="num mono">{r.caught_by_rules}</td>
                    <td className="num mono" style={{ fontWeight: 700, color: "#0284C7" }}>
                      {r.caught_by_ml_only}
                    </td>
                    <td className="num mono">{r.missed_by_all}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* TECHNICAL MODEL EVALUATION & SHAP */}
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Technical Evaluation: Rules Baseline vs AI Anomaly Detector</h2>
            <div className="section-sub">
              Split strictly by sample ID ({mm.split_info.train_samples} train samples / {mm.split_info.test_samples} unseen
              test samples, {mm.split_info.sample_id_overlap} overlap) so results reflect real unseen samples.
            </div>
          </div>
        </div>

        <div className="table-wrap" style={{ marginBottom: 20 }}>
          <table>
            <thead>
              <tr>
                <th>Detection Method (Unseen Test Samples)</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1 Score</th>
                <th>TP / FP / FN</th>
                <th>PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {[
                { name: "Rules-Only Baseline (all test rows)", m: mm.rules_only_baseline },
                { name: "AI Model Alone (all test rows)", m: mm.ml_model_all_test },
                { name: "AI on Rule-Missed Errors (subtle shifts)", m: mm.ml_on_rule_missed },
                { name: "Rules + AI Combined (all test rows)", m: mm.rules_plus_ml_combined },
              ].map((row) => (
                <tr key={row.name}>
                  <td style={{ fontWeight: 600 }}>{row.name}</td>
                  <td className="num mono">{(row.m.precision * 100).toFixed(1)}%</td>
                  <td className="num mono">{(row.m.recall * 100).toFixed(1)}%</td>
                  <td className="num mono">{row.m.f1.toFixed(3)}</td>
                  <td className="num mono">
                    {row.m.tp} / {row.m.fp} / {row.m.fn}
                  </td>
                  <td className="num mono">{row.m.pr_auc !== undefined ? row.m.pr_auc.toFixed(3) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card-soft">
          <div className="field-label">What Signals Tell the AI a Reading Looks Wrong (Mean |SHAP|)</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {mm.global_shap_importance.slice(0, 7).map((item) => {
              const pct = (item.mean_abs_shap / maxShap) * 100;
              return (
                <div key={item.feature}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 3 }}>
                    <span>{item.label}</span>
                    <strong className="mono">{item.mean_abs_shap.toFixed(4)}</strong>
                  </div>
                  <div className="gauge-track" style={{ height: 8 }}>
                    <div
                      className="gauge-fill"
                      style={{ width: `${pct}%`, background: "var(--gradient-primary)" }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
