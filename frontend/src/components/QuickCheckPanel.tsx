import { useEffect, useState } from "react";
import { QuickCheckResponse, fetchLimits, runQuickCheck } from "../api";

function verdictClass(verdict: string): string {
  if (verdict === "UNSAFE") return "verdict-stamp unsafe";
  if (verdict === "SAFE") return "verdict-stamp safe";
  return "verdict-stamp";
}

interface LimitItem {
  food_type: string;
  parameter: string;
  limit: number;
  unit: string;
  citation: string;
  is_official_fssai: boolean;
}

export function QuickCheckPanel({
  onAuditUpdated,
  compact = false,
}: {
  onAuditUpdated: () => void;
  compact?: boolean;
}) {
  const [limits, setLimits] = useState<LimitItem[]>([]);
  const [foodType, setFoodType] = useState("Spices (Chilli/Turmeric)");
  const [parameter, setParameter] = useState("Total Aflatoxins");
  const [valueInput, setValueInput] = useState("0.042");
  const [unit, setUnit] = useState("mg/kg");
  const [sampleId, setSampleId] = useState("INSPECT-101");

  const [result, setResult] = useState<QuickCheckResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    fetchLimits()
      .then((res) => setLimits(res.limits))
      .catch(() => {});
  }, []);

  const foodTypes = Array.from(new Set(limits.map((l) => l.food_type)));
  const paramsForFood = limits.filter((l) => l.food_type === foodType).map((l) => l.parameter);

  function handleFoodChange(nextFood: string) {
    setFoodType(nextFood);
    const matching = limits.filter((l) => l.food_type === nextFood);
    if (matching.length > 0) {
      setParameter(matching[0].parameter);
    }
  }

  async function executeCheck(saveToAudit: boolean) {
    const num = Number(valueInput);
    if (valueInput.trim() === "" || Number.isNaN(num)) {
      setError("Please enter a valid numeric reading.");
      return;
    }
    setBusy(true);
    setError(null);
    if (saveToAudit) setSavedNotice(null);
    try {
      const res = await runQuickCheck({
        food_type: foodType,
        parameter,
        value: num,
        unit,
        sample_id: sampleId || "QUICK-CHECK",
        save_to_audit: saveToAudit,
      });
      setResult(res);
      if (saveToAudit) {
        setSavedNotice(`Saved ${sampleId || "QUICK-CHECK"} to Audit Log.`);
        onAuditUpdated();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Quick check failed.");
    } finally {
      setBusy(false);
    }
  }

  // Live auto-recalculate whenever food, parameter, value, or unit changes
  useEffect(() => {
    if (limits.length === 0) return;
    const num = Number(valueInput);
    if (valueInput.trim() === "" || Number.isNaN(num)) return;
    const timer = setTimeout(() => {
      void executeCheck(false);
    }, 120);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [limits.length, foodType, parameter, valueInput, unit]);

  const pctBar =
    result?.pct_of_limit !== null && result?.pct_of_limit !== undefined
      ? Math.min(100, Math.max(3, result.pct_of_limit))
      : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Instant Food Contaminant &amp; Unit Checker</h2>
            <div className="section-sub">
              Pick a food product, enter any test reading and unit — live conversion &amp; FSSAI limit gauge update
              instantly.
            </div>
          </div>
          {result && <span className={verdictClass(result.verdict)}>{result.verdict}</span>}
        </div>

        {/* Clickable colorful food product chips */}
        {foodTypes.length > 0 && (
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 16 }}>
            {foodTypes.map((ft) => {
              const active = ft === foodType;
              return (
                <button
                  key={ft}
                  type="button"
                  onClick={() => handleFoodChange(ft)}
                  className={active ? "btn sm" : "btn secondary sm"}
                >
                  {ft}
                </button>
              );
            })}
          </div>
        )}

        <div className="grid-2" style={{ marginBottom: 14 }}>
          <div>
            <label className="field-label">Contaminant / Parameter</label>
            <select value={parameter} onChange={(e) => setParameter(e.target.value)}>
              {(paramsForFood.length > 0 ? paramsForFood : ["Total Aflatoxins"]).map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
            <div>
              <label className="field-label">Value</label>
              <input
                type="number"
                step="any"
                value={valueInput}
                onChange={(e) => setValueInput(e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Unit</label>
              <select value={unit} onChange={(e) => setUnit(e.target.value)}>
                <option value="ug/kg">ug/kg</option>
                <option value="ppb">ppb</option>
                <option value="mg/kg">mg/kg</option>
                <option value="ppm">ppm</option>
                <option value="mg/100g">mg/100g</option>
                <option value="g/kg">g/kg</option>
              </select>
            </div>
            <div>
              <label className="field-label">Ref ID</label>
              <input type="text" value={sampleId} onChange={(e) => setSampleId(e.target.value)} />
            </div>
          </div>
        </div>

        {result && (
          <div className="card-soft" style={{ marginBottom: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
              <div>
                <strong style={{ fontSize: 18 }} className="num">
                  {result.normalized_value ?? "INVALID"} {result.limit_unit}
                </strong>{" "}
                <span style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>
                  (Limit: {result.limit} {result.limit_unit} · {result.citation})
                </span>
              </div>
              <strong className="mono" style={{ fontSize: 13 }}>
                {result.pct_of_limit !== null ? `${result.pct_of_limit}% of limit` : "—"}
              </strong>
            </div>
            <div className="gauge-track" style={{ height: 11 }}>
              <div
                className="gauge-fill"
                style={{
                  width: `${pctBar}%`,
                  background: result.verdict === "UNSAFE" ? "#EF4444" : "#10B981",
                }}
              />
            </div>
          </div>
        )}

        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <button type="button" className="btn sm" disabled={busy} onClick={() => void executeCheck(true)}>
            Save Check to Audit Log
          </button>
          {savedNotice && <span className="tag-pill">{savedNotice}</span>}
        </div>

        {error && <div className="error-banner" style={{ marginTop: 12 }}>{error}</div>}
      </section>

      {!compact && result && (
        <section className="card">
          <div className="section-head">
            <div>
              <h3>What-If Sensitivity Matrix</h3>
              <div className="section-sub">
                Shows how this same reading behaves if mistyped by 10&times; or recorded under the wrong unit
              </div>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th>Test Reading</th>
                  <th>Converted to {result.limit_unit}</th>
                  <th>Resulting Verdict</th>
                </tr>
              </thead>
              <tbody>
                {result.sensitivity.map((s) => (
                  <tr key={s.scenario}>
                    <td style={{ fontWeight: 600 }}>{s.scenario}</td>
                    <td className="num mono">
                      {s.test_value} {s.test_unit}
                    </td>
                    <td className="num mono">
                      {s.normalized_value !== null ? `${s.normalized_value} ${result.limit_unit}` : "INVALID"}
                    </td>
                    <td>
                      <span className={verdictClass(s.verdict)}>{s.verdict}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
