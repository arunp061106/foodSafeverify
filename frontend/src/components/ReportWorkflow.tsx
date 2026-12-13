import { AnimatePresence, motion } from "framer-motion";
import { DragEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import {
  ExtractedMeasurement,
  LimitCheckResponse,
  ReportUploadResponse,
  ReviewResponse,
  checkReportLimits,
  fetchSampleCertificatePdf,
  scoreReportAnomalies,
  uploadReportFile,
} from "../api";
import { HowItWorksDemo } from "./HowItWorksDemo";

type ProcessStepKey = "read" | "review" | "limits" | "anomalies";
type StepStatus = "idle" | "running" | "waiting" | "done" | "failed";

interface EditableRow extends ExtractedMeasurement {
  initialValue: number | null;
  initialUnit: string;
}

const MAX_CLIENT_BYTES = 5 * 1024 * 1024;
const ALLOWED_EXTS = [".pdf", ".png", ".jpg", ".jpeg"];

function verdictClass(verdict: string): string {
  if (verdict === "UNSAFE") return "verdict-stamp unsafe";
  if (verdict === "SAFE") return "verdict-stamp safe";
  return "verdict-stamp";
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function computeClientNaiveVerdict(val: number | null, limit: number | null): string {
  if (val === null || limit === null || limit <= 0) return "INDETERMINATE";
  if (val < 0) return "INVALID";
  return val > limit ? "UNSAFE" : "SAFE";
}

function humanizeRuleFlag(flag: string): string {
  switch (flag) {
    case "RULE_MISSING_VALUE":
      return "Missing number";
    case "RULE_NEGATIVE_VALUE":
      return "Negative number (invalid)";
    case "RULE_DUPLICATE_RECORD":
      return "Duplicate entry";
    case "RULE_UNIT_MISMATCH":
      return "Wrong measurement unit";
    case "RULE_EXTREME_OUTLIER":
      return "Extreme value spike";
    default:
      return flag;
  }
}

export function ReportWorkflow({ onAuditUpdated }: { onAuditUpdated: () => void }) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [demoCollapsed, setDemoCollapsed] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localImageUrl, setLocalImageUrl] = useState<string | null>(null);
  const [uploadResult, setUploadResult] = useState<ReportUploadResponse | null>(null);

  const [stepStates, setStepStates] = useState<Record<ProcessStepKey, StepStatus>>({
    read: "idle",
    review: "idle",
    limits: "idle",
    anomalies: "idle",
  });
  const [failedStep, setFailedStep] = useState<ProcessStepKey | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [sampleId, setSampleId] = useState("");
  const [foodType, setFoodType] = useState("Spices (Chilli/Turmeric)");
  const [reviewerName, setReviewerName] = useState("QA Reviewer");
  const [reviewerNotes, setReviewerNotes] = useState("");
  const [records, setRecords] = useState<EditableRow[]>([]);

  const [limitsResult, setLimitsResult] = useState<LimitCheckResponse | null>(null);
  const [verifiedResult, setVerifiedResult] = useState<ReviewResponse | null>(null);
  const [selectedParam, setSelectedParam] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (localImageUrl) URL.revokeObjectURL(localImageUrl);
    };
  }, [localImageUrl]);

  function validateFileClient(file: File): string | null {
    const lower = file.name.toLowerCase();
    const hasAllowed = ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
    if (!hasAllowed) {
      return `Unsupported file type "${file.name}". Please upload a PDF, PNG, or JPG report.`;
    }
    if (file.size === 0) {
      return `The file "${file.name}" is empty (0 bytes).`;
    }
    if (file.size > MAX_CLIENT_BYTES) {
      return `File "${file.name}" is ${formatFileSize(file.size)}, which exceeds the 5 MB limit.`;
    }
    return null;
  }

  async function processUploadedFile(file: File) {
    setSelectedFile(file);
    if (localImageUrl) {
      URL.revokeObjectURL(localImageUrl);
      setLocalImageUrl(null);
    }
    if (file.type.startsWith("image/")) {
      setLocalImageUrl(URL.createObjectURL(file));
    }

    setErrorMsg(null);
    setFailedStep(null);
    setLimitsResult(null);
    setVerifiedResult(null);
    setSelectedParam(null);

    const validationErr = validateFileClient(file);
    if (validationErr) {
      setUploadResult(null);
      setRecords([]);
      setFailedStep("read");
      setStepStates({ read: "failed", review: "idle", limits: "idle", anomalies: "idle" });
      setErrorMsg(validationErr);
      return;
    }

    setStepStates({ read: "running", review: "idle", limits: "idle", anomalies: "idle" });
    try {
      const res = await uploadReportFile(file);
      setUploadResult(res);
      setSampleId(res.extracted.sample_id);
      setFoodType(res.extracted.food_type);
      setRecords(
        res.extracted.records.map((r) => ({
          ...r,
          initialValue: r.value,
          initialUnit: r.unit,
        }))
      );
      setDemoCollapsed(true);
      setStepStates({ read: "done", review: "waiting", limits: "idle", anomalies: "idle" });
      onAuditUpdated();
    } catch (err) {
      setFailedStep("read");
      setStepStates({ read: "failed", review: "idle", limits: "idle", anomalies: "idle" });
      setErrorMsg(
        err instanceof Error
          ? `Could not read report: ${err.message}`
          : "Could not read report. Check that the file is a valid PDF, PNG, or JPG."
      );
    }
  }

  async function handleTrySample() {
    setErrorMsg(null);
    setFailedStep(null);
    setStepStates({ read: "running", review: "idle", limits: "idle", anomalies: "idle" });
    try {
      const pdfFile = await fetchSampleCertificatePdf("cert-fs-1042", "certificate_FS-1042.pdf");
      await processUploadedFile(pdfFile);
    } catch (err) {
      setFailedStep("read");
      setStepStates({ read: "failed", review: "idle", limits: "idle", anomalies: "idle" });
      setErrorMsg(err instanceof Error ? err.message : "Failed to load sample report.");
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void processUploadedFile(file);
  }

  function handleDropZoneKey(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInputRef.current?.click();
    }
  }

  function updateRow(idx: number, patch: Partial<EditableRow>) {
    setRecords((prev) => prev.map((r, i) => (i === idx ? { ...r, ...patch } : r)));
  }

  async function runChecksFromStep(startAt: "limits" | "anomalies" = "limits") {
    if (!uploadResult) return;
    setErrorMsg(null);
    setFailedStep(null);

    const payload = {
      sample_id: sampleId,
      food_type: foodType,
      reviewer_name: reviewerName || "QA Reviewer",
      reviewer_notes: reviewerNotes,
      records: records.map(({ parameter, value, unit, limit, limit_unit }) => ({
        parameter,
        value,
        unit,
        limit,
        limit_unit,
      })),
    };

    if (startAt === "limits") {
      setVerifiedResult(null);
      setStepStates({ read: "done", review: "done", limits: "running", anomalies: "idle" });
      try {
        const limRes = await checkReportLimits(uploadResult.report_id, payload);
        setLimitsResult(limRes);
      } catch (err) {
        setFailedStep("limits");
        setStepStates({ read: "done", review: "waiting", limits: "failed", anomalies: "idle" });
        setErrorMsg(err instanceof Error ? `Checking limits failed: ${err.message}` : "Checking limits failed.");
        return;
      }
    }

    setStepStates({ read: "done", review: "done", limits: "done", anomalies: "running" });
    try {
      const scoreRes = await scoreReportAnomalies(uploadResult.report_id, payload);
      setVerifiedResult(scoreRes);
      setStepStates({ read: "done", review: "done", limits: "done", anomalies: "done" });
      const firstFlagged = scoreRes.records.find((r) => r.ml_flagged || r.rule_flagged);
      setSelectedParam(firstFlagged ? firstFlagged.parameter : scoreRes.records[0]?.parameter ?? null);
      onAuditUpdated();
    } catch (err) {
      setFailedStep("anomalies");
      setStepStates({ read: "done", review: "done", limits: "done", anomalies: "failed" });
      setErrorMsg(
        err instanceof Error
          ? `Looking for unusual values failed: ${err.message}`
          : "Looking for unusual values failed."
      );
    }
  }

  function handleRetry() {
    if (failedStep === "read" && selectedFile) {
      void processUploadedFile(selectedFile);
    } else if (failedStep === "limits") {
      void runChecksFromStep("limits");
    } else if (failedStep === "anomalies") {
      void runChecksFromStep("anomalies");
    }
  }

  const previewSrc = localImageUrl || uploadResult?.preview_url || null;
  const activeExtractedRow = records.find((r) => r.parameter === selectedParam) ?? null;
  const activeVerifiedRow = verifiedResult?.records.find((r) => r.parameter === selectedParam) ?? null;
  const isBusy =
    stepStates.read === "running" ||
    stepStates.limits === "running" ||
    stepStates.anomalies === "running";

  const processCards: Array<{ key: ProcessStepKey; title: string; desc: string }> = [
    {
      key: "read",
      title: "1. Reading report",
      desc: "Reads test numbers and units from your file.",
    },
    {
      key: "review",
      title: "2. You check the values",
      desc: "Pauses until you verify or edit the readings.",
    },
    {
      key: "limits",
      title: "3. Checking limits",
      desc: "Compares numbers against official safety limits.",
    },
    {
      key: "anomalies",
      title: "4. Looking for unusual values",
      desc: "Spots hidden typos that slip under the safety limit.",
    },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* BLOCK 1: INTERACTIVE DEMO ABOVE UPLOAD */}
      <HowItWorksDemo
        collapsed={demoCollapsed}
        onToggleCollapse={() => setDemoCollapsed((c) => !c)}
      />

      {/* BLOCK 2: UNIFIED UPLOAD + 4-STEP PROGRESS CARD */}
      <section className="card">
        <div className="section-head">
          <div>
            <h2>Check a Laboratory Report</h2>
            <div className="section-sub">
              Upload a PDF, PNG, or JPG report (max 5 MB), or click Try a sample report to see a full check.
            </div>
          </div>
          <button
            type="button"
            className="btn no-print"
            disabled={isBusy}
            onClick={() => void handleTrySample()}
          >
            Try a sample report
          </button>
        </div>

        {/* Integrated 4-step progress strip */}
        <div className="process-rail" style={{ marginBottom: 16 }} aria-label="Report verification progress">
          {processCards.map((card) => {
            const st = stepStates[card.key];
            const badgeText =
              st === "running"
                ? "Running"
                : st === "waiting"
                ? "Your turn"
                : st === "done"
                ? "Done"
                : st === "failed"
                ? "Failed"
                : "Waiting";
            return (
              <div key={card.key} className={`process-step-card ${st === "waiting" ? "active" : st}`}>
                <div className="process-step-title">
                  <span>{card.title}</span>
                  <span className="tag-pill" style={{ margin: 0, fontSize: 10.5 }}>
                    {badgeText}
                  </span>
                </div>
                <div className="process-step-desc">{card.desc}</div>
              </div>
            );
          })}
        </div>

        <div
          role="button"
          tabIndex={0}
          aria-label="Upload PDF, PNG, or JPG laboratory report by dropping a file or pressing Enter"
          className={`drop-zone no-print ${dragActive ? "drag-active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={handleDropZoneKey}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg"
            style={{ display: "none" }}
            disabled={isBusy}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void processUploadedFile(f);
              e.target.value = "";
            }}
          />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 16 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
              <svg width="50" height="50" viewBox="0 0 54 54" aria-hidden="true">
                <defs>
                  <linearGradient id="upGrad" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#5B46F6" />
                    <stop offset="100%" stopColor="#7C3AED" />
                  </linearGradient>
                </defs>
                <rect x="3" y="3" width="48" height="48" rx="14" fill="url(#upGrad)" />
                <path
                  d="M27 36V18M27 18L20 25M27 18L34 25"
                  stroke="#FFFFFF"
                  strokeWidth="3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  fill="none"
                />
              </svg>
              <div>
                <div style={{ fontSize: 15.5, fontWeight: 700 }}>
                  {dragActive
                    ? "Drop file now to extract values"
                    : "Drop a PDF, PNG, or JPG report here, or click to select"}
                </div>
                <div style={{ fontSize: 12.8, color: "var(--ink-secondary)", marginTop: 2 }}>
                  Works with keyboard (Enter or Space) · Max 5 MB
                </div>
              </div>
            </div>

            {selectedFile && (
              <div className="card-soft" style={{ background: "#FFFFFF", minWidth: 220 }}>
                <div className="mono" style={{ fontSize: 12.5, fontWeight: 700 }}>
                  {selectedFile.name}
                </div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                  {formatFileSize(selectedFile.size)}
                </div>
              </div>
            )}
          </div>
        </div>

        {errorMsg && (
          <div
            className="error-banner"
            role="alert"
            style={{
              marginTop: 14,
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <div>
              {failedStep ? `Stopped at "${processCards.find((p) => p.key === failedStep)?.title}": ` : ""}
              {errorMsg}
            </div>
            {failedStep && (selectedFile || uploadResult) && (
              <button type="button" className="btn secondary sm" onClick={handleRetry}>
                Retry Step
              </button>
            )}
          </div>
        )}
      </section>

      {/* BLOCK 3: HUMAN REVIEW + CERTIFICATE PREVIEW (SHOWN ONLY AFTER UPLOAD) */}
      {uploadResult && (
        <section className="card">
          <div className="section-head">
            <div>
              <h2>You Check the Values — Sample {sampleId}</h2>
              <div className="section-sub">
                Review each extracted number below, make any needed correction, then click{" "}
                <strong>Confirm Values &amp; Run Checks</strong>. Click any row to see where it came from.
              </div>
            </div>
            {verifiedResult && (
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <span className={verdictClass(verifiedResult.overall_verdict)}>
                  Overall: {verifiedResult.overall_verdict}
                </span>
                <a
                  className="btn secondary sm no-print"
                  href={`/api/reports/${encodeURIComponent(verifiedResult.report_id)}/certificate.pdf`}
                  download
                >
                  Download PDF Certificate
                </a>
                <button type="button" className="btn secondary sm no-print" onClick={() => window.print()}>
                  Print View
                </button>
              </div>
            )}
          </div>

          <div className="review-split">
            <div>
              <div className="grid-2 no-print" style={{ marginBottom: 16 }}>
                <div>
                  <label className="field-label">Sample ID</label>
                  <input type="text" value={sampleId} onChange={(e) => setSampleId(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">Food Type</label>
                  <select value={foodType} onChange={(e) => setFoodType(e.target.value)}>
                    <option value="Spices (Chilli/Turmeric)">Spices (Chilli/Turmeric)</option>
                    <option value="Liquid Milk">Liquid Milk</option>
                    <option value="Apple Juice">Apple Juice</option>
                    <option value="Wheat">Wheat</option>
                    <option value="Marine Fish">Marine Fish</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Reviewer Name</label>
                  <input type="text" value={reviewerName} onChange={(e) => setReviewerName(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">Review Note (optional)</label>
                  <input
                    type="text"
                    placeholder="e.g., Fixed typo from 4.2 to 42.0 after checking sheet"
                    value={reviewerNotes}
                    onChange={(e) => setReviewerNotes(e.target.value)}
                  />
                </div>
              </div>

              <div className="table-wrap" style={{ marginBottom: 16 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Substance Tested</th>
                      <th style={{ width: 125 }}>Value</th>
                      <th style={{ width: 105 }}>Unit</th>
                      <th>Safety Limit</th>
                      <th>Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {records.map((rec, idx) => {
                      const limRow = limitsResult?.records.find((r) => r.parameter === rec.parameter);
                      const verRow = verifiedResult?.records.find((r) => r.parameter === rec.parameter);
                      const isFlagged = Boolean(verRow?.ml_flagged || verRow?.rule_flagged || limRow?.rule_flagged);
                      const isSelected = selectedParam === rec.parameter;
                      const valueChanged = rec.value !== rec.initialValue;
                      const oldVerdict = computeClientNaiveVerdict(rec.initialValue, rec.limit);
                      const newVerdict = verRow?.deterministic_verdict ?? limRow?.deterministic_verdict ?? null;

                      return (
                        <motion.tr
                          key={`${rec.parameter}-${idx}`}
                          initial={{ opacity: 0, y: 6 }}
                          animate={{
                            opacity: 1,
                            y: 0,
                            backgroundColor: isFlagged
                              ? ["#FEF3C7", isSelected ? "#F6F8FF" : "#FFFFFF"]
                              : isSelected
                              ? "#F6F8FF"
                              : "#FFFFFF",
                          }}
                          transition={{ duration: isFlagged ? 0.6 : 0.2 }}
                          onClick={() => setSelectedParam(rec.parameter)}
                          style={{ cursor: "pointer" }}
                        >
                          <td>
                            <div style={{ fontWeight: 700 }}>{rec.parameter}</div>
                            {valueChanged && newVerdict && (
                              <div className="correction-diff">
                                Changed:{" "}
                                <span className="mono">
                                  {rec.initialValue ?? "MISSING"} &rarr; {rec.value ?? "MISSING"} {rec.unit}
                                </span>
                                {oldVerdict !== newVerdict && (
                                  <div style={{ marginTop: 4 }}>
                                    Verdict:{" "}
                                    <span className={verdictClass(oldVerdict)}>{oldVerdict}</span> &rarr;{" "}
                                    <span className={verdictClass(newVerdict)}>{newVerdict}</span>
                                  </div>
                                )}
                              </div>
                            )}
                          </td>
                          <td>
                            <input
                              type="number"
                              step="any"
                              aria-label={`${rec.parameter} value`}
                              placeholder="MISSING"
                              value={rec.value === null ? "" : rec.value}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) =>
                                updateRow(idx, {
                                  value: e.target.value === "" ? null : Number(e.target.value),
                                })
                              }
                            />
                          </td>
                          <td>
                            <input
                              type="text"
                              aria-label={`${rec.parameter} unit`}
                              value={rec.unit}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => updateRow(idx, { unit: e.target.value })}
                            />
                          </td>
                          <td className="num mono">
                            {rec.limit ?? "—"} {rec.limit_unit}
                          </td>
                          <td>
                            {verRow ? (
                              <div style={{ display: "flex", flexDirection: "column", gap: 4, alignItems: "flex-start" }}>
                                <span className={verdictClass(verRow.deterministic_verdict)}>
                                  {verRow.deterministic_verdict}
                                </span>
                                {(verRow.ml_flagged || verRow.rule_flagged) && (
                                  <span className="tag-pill warn">
                                    {verRow.rule_flagged
                                      ? humanizeRuleFlag(verRow.rule_flags[0])
                                      : "Unusual value — double-check"}
                                  </span>
                                )}
                              </div>
                            ) : limRow ? (
                              <span className={verdictClass(limRow.deterministic_verdict)}>
                                {limRow.deterministic_verdict}
                              </span>
                            ) : (
                              <span className="tag-pill">Needs confirmation</span>
                            )}
                          </td>
                        </motion.tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="no-print" style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
                <button
                  type="button"
                  className="btn"
                  disabled={isBusy}
                  onClick={() => void runChecksFromStep("limits")}
                >
                  {stepStates.limits === "running"
                    ? "Checking limits..."
                    : stepStates.anomalies === "running"
                    ? "Looking for unusual values..."
                    : verifiedResult
                    ? "Re-check After Correction"
                    : "Confirm Values & Run Checks"}
                </button>
              </div>

              {verifiedResult &&
                verifiedResult.overall_verdict === "SAFE" &&
                verifiedResult.records.some((r) => r.ml_flagged || r.rule_flagged) && (
                  <div className="correction-diff" style={{ marginTop: 14 }}>
                    <strong>Caution — Do Not Release Without Checking Source:</strong> All numbers are below limits so
                    this report looks <strong>SAFE</strong> on paper, but{" "}
                    <strong>
                      {verifiedResult.records
                        .filter((r) => r.ml_flagged || r.rule_flagged)
                        .map((r) => r.parameter)
                        .join(", ")}
                    </strong>{" "}
                    looks unusually low compared to the other readings. Check the original lab sheet (e.g., if{" "}
                    <span className="mono">4.2</span> was actually <span className="mono">42.0</span>) and re-check.
                  </div>
                )}
            </div>

            {/* RIGHT: Certificate Visual Preview + Plain-English Inspection Drawer */}
            <div>
              {previewSrc ? (
                <div className="card-soft">
                  <div className="field-label">
                    Original Report Preview{" "}
                    {activeExtractedRow?.bbox ? "— Highlighting Selected Row" : ""}
                  </div>
                  <div className="preview-frame">
                    <img src={previewSrc} alt={`Preview of ${uploadResult.filename}`} />
                    {activeExtractedRow?.bbox && (
                      <div
                        className="bbox-highlight"
                        aria-label={`Highlighted source region for ${activeExtractedRow.parameter}`}
                        style={{
                          left: `${activeExtractedRow.bbox.x * 100}%`,
                          top: `${activeExtractedRow.bbox.y * 100}%`,
                          width: `${activeExtractedRow.bbox.w * 100}%`,
                          height: `${activeExtractedRow.bbox.h * 100}%`,
                        }}
                      />
                    )}
                  </div>
                </div>
              ) : (
                <div className="card-soft">
                  <div className="field-label">Source Line</div>
                  <div className="mono" style={{ fontSize: 12 }}>
                    {activeExtractedRow?.raw_text_snippet || "Click any row on the left to inspect it."}
                  </div>
                </div>
              )}

              <AnimatePresence mode="wait">
                {selectedParam && (
                  <motion.aside
                    key={selectedParam}
                    className="side-drawer"
                    initial={{ opacity: 0, x: 16 }}
                    animate={{ opacity: 1, x: 0 }}
                    exit={{ opacity: 0, x: 16 }}
                    transition={{ duration: 0.2 }}
                    aria-label="Parameter inspection panel"
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                      <h4 style={{ fontSize: 15 }}>{selectedParam}</h4>
                      {activeVerifiedRow && (
                        <span className={verdictClass(activeVerifiedRow.deterministic_verdict)}>
                          {activeVerifiedRow.deterministic_verdict}
                        </span>
                      )}
                    </div>

                    {activeVerifiedRow ? (
                      <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12.8 }}>
                        <div>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                            <strong>Likelihood of Data Error</strong>
                            <strong className="mono">
                              {(activeVerifiedRow.ml_risk_score * 100).toFixed(0)}%
                            </strong>
                          </div>
                          <div className="gauge-track">
                            <div
                              className="gauge-fill"
                              style={{
                                width: `${Math.min(100, activeVerifiedRow.ml_risk_score * 100)}%`,
                                background: activeVerifiedRow.ml_flagged
                                  ? "var(--gradient-amber)"
                                  : "var(--gradient-cyan)",
                              }}
                            />
                          </div>
                        </div>

                        {activeVerifiedRow.shap_top_drivers?.length > 0 && (
                          <div>
                            <div className="field-label" style={{ marginBottom: 6 }}>
                              Why This Was Flagged (Top Signals)
                            </div>
                            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                              {activeVerifiedRow.shap_top_drivers.map((d) => {
                                const pct = Math.min(100, Math.abs(d.shap_impact) * 260);
                                return (
                                  <div key={d.feature}>
                                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.8 }}>
                                      <span>{d.label}</span>
                                      <span className="mono">
                                        {d.shap_impact >= 0 ? "+" : ""}
                                        {d.shap_impact.toFixed(2)}
                                      </span>
                                    </div>
                                    <div className="gauge-track" style={{ height: 6 }}>
                                      <div
                                        className="gauge-fill"
                                        style={{
                                          width: `${pct}%`,
                                          background: d.shap_impact >= 0 ? "#5B46F6" : "#0EA5E9",
                                        }}
                                      />
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}

                        <div className="correction-diff">
                          <strong>What if a decimal point is misplaced?</strong> Typing 10&times; smaller gives{" "}
                          <span className={verdictClass(activeVerifiedRow.sensitivity_impact.if_0_1x_decimal_shift)}>
                            {activeVerifiedRow.sensitivity_impact.if_0_1x_decimal_shift}
                          </span>
                        </div>

                        <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                          Limit source: {activeVerifiedRow.citation}
                        </div>
                      </div>
                    ) : (
                      <div style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
                        Click <strong>Confirm Values &amp; Run Checks</strong> to see limit results and error signals.
                      </div>
                    )}
                  </motion.aside>
                )}
              </AnimatePresence>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
