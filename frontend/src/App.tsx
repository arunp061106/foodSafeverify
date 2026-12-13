import { MotionConfig } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import { AuditLogRow, OverviewResponse, fetchAuditLogs, fetchOverview } from "./api";
import { AuditLogTable } from "./components/AuditLogTable";
import { DatasetAuditPanel } from "./components/DatasetAuditPanel";
import { FlipCaseStudy } from "./components/FlipCaseStudy";
import { QuickCheckPanel } from "./components/QuickCheckPanel";
import { ReportWorkflow } from "./components/ReportWorkflow";

type TabId = "verify" | "quick" | "batch" | "evidence" | "audit";

export default function App() {
  const [tab, setTab] = useState<TabId>("verify");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [logs, setLogs] = useState<AuditLogRow[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refreshLogs = useCallback(() => {
    fetchAuditLogs()
      .then((res) => setLogs(res.logs))
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetchOverview()
      .then(setOverview)
      .catch((e) => setLoadError(e instanceof Error ? e.message : "Failed to load overview"));
    refreshLogs();
  }, [refreshLogs]);

  return (
    <MotionConfig reducedMotion="user">
      <div className="app-layout">
        {/* LEFT SIDEBAR NAVIGATION */}
        <aside className="sidebar no-print">
          <div className="brand-lockup">
            <div className="brand-icon" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M12 2L4 5v6c0 5.5 3.4 10.6 8 12 4.6-1.4 8-6.5 8-12V5l-8-3z" />
                <path d="M9 12l2 2 4-4" />
              </svg>
            </div>
            <div>
              <div className="brand-title">FoodSafe Verify</div>
              <div className="brand-sub">Lab Report Safety Check</div>
            </div>
          </div>

          <nav className="nav-list" aria-label="Primary Navigation">
            <button
              type="button"
              className={`nav-item ${tab === "verify" ? "active" : ""}`}
              onClick={() => setTab("verify")}
            >
              <span>1. Verify a Report</span>
            </button>
            <button
              type="button"
              className={`nav-item ${tab === "quick" ? "active" : ""}`}
              onClick={() => setTab("quick")}
            >
              <span>2. Quick Limit &amp; Unit Check</span>
            </button>
            <button
              type="button"
              className={`nav-item ${tab === "batch" ? "active" : ""}`}
              onClick={() => setTab("batch")}
            >
              <span>3. Bulk CSV &amp; FSSAI Limits</span>
            </button>
            <button
              type="button"
              className={`nav-item ${tab === "evidence" ? "active" : ""}`}
              onClick={() => setTab("evidence")}
            >
              <span>4. Error Impact Study</span>
            </button>
            <button
              type="button"
              className={`nav-item ${tab === "audit" ? "active" : ""}`}
              onClick={() => {
                setTab("audit");
                refreshLogs();
              }}
            >
              <span>5. Saved Audit Log ({logs.length})</span>
            </button>
          </nav>

          <div className="sidebar-footer">
            <div className="status-pill" style={{ marginBottom: 10 }}>
              <span className="status-dot" />
              Deterministic Rules Active
            </div>
            <div style={{ lineHeight: 1.5 }}>
              <strong>Safety Guarantee:</strong> AI only extracts text and flags unusual values.{" "}
              <strong>SAFE</strong> / <strong>UNSAFE</strong> decisions always come from official regulatory limits.
            </div>
            <div style={{ marginTop: 10, fontSize: 11, color: "var(--ink-muted)", lineHeight: 1.45 }}>
              Benchmark data is synthetic. Official limits cite FSSAI (2011); others are marked illustrative.
            </div>
          </div>
        </aside>

        {/* MAIN STAGE */}
        <main className="main-stage">
          <header className="top-hero-bar">
            <div style={{ maxWidth: 740 }}>
              <div
                style={{
                  fontSize: 12,
                  fontWeight: 700,
                  color: "var(--primary)",
                  textTransform: "uppercase",
                  letterSpacing: "0.06em",
                }}
              >
                Food Laboratory Verification Workbench
              </div>
              <h1 style={{ fontSize: 25, marginTop: 4, lineHeight: 1.22 }}>
                Verify lab reports, convert units, and catch data errors before batch release.
              </h1>
              <p style={{ margin: "8px 0 0", fontSize: 14, color: "var(--ink-secondary)" }}>
                Upload a PDF or photo certificate for human-reviewed verification, run an instant unit &amp; limit check,
                or validate full CSV batches against FSSAI (2011) limits.
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="btn secondary sm" onClick={() => setTab("quick")}>
                Open Quick Calculator
              </button>
            </div>
          </header>

          {loadError && <div className="error-banner">{loadError}</div>}

          {tab === "verify" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              <ReportWorkflow onAuditUpdated={refreshLogs} />
              <QuickCheckPanel onAuditUpdated={refreshLogs} compact />
            </div>
          )}
          {tab === "quick" && <QuickCheckPanel onAuditUpdated={refreshLogs} />}
          {tab === "batch" && <DatasetAuditPanel onAuditUpdated={refreshLogs} />}
          {tab === "evidence" && overview && <FlipCaseStudy data={overview} />}
          {tab === "audit" && <AuditLogTable logs={logs} onRefresh={refreshLogs} />}
        </main>
      </div>
    </MotionConfig>
  );
}
