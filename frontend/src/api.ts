export interface ShapDriver {
  feature: string;
  label: string;
  feature_value: number;
  shap_impact: number;
}

export interface FlagshipExample {
  sample_id: string;
  food_type: string;
  parameter: string;
  citation: string;
  is_official_fssai: boolean;
  is_synthetic: boolean;
  before_error: {
    value: number;
    unit: string;
    limit: number;
    verdict: string;
  };
  after_error: {
    error_type: string;
    error_detail: string;
    value: number;
    unit: string;
    limit: number;
    verdict: string;
  };
  rule_flagged: boolean;
  rule_flags: string[];
  ml_risk_score: number;
  ml_flagged: boolean;
  shap_top_drivers: ShapDriver[];
  sample_peers: Array<{
    parameter: string;
    reported_value: number | null;
    unit: string;
    limit: number;
    deterministic_verdict: string;
    ml_risk_score: number;
  }>;
}

export interface MetricBlock {
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  support_positive: number;
  support_total: number;
  roc_auc?: number;
  pr_auc?: number;
}

export interface ImpactRow {
  error_type: string;
  total_errors: number;
  unsafe_to_safe_flips: number;
  safe_to_unsafe_flips: number;
  to_indeterminate: number;
  total_verdict_disruptions: number;
  caught_by_rules: number;
  caught_by_ml_only: number;
  caught_by_combined: number;
  missed_by_all: number;
  unsafe_to_safe_caught_by_rules: number;
  unsafe_to_safe_caught_by_ml_only: number;
}

export interface OverviewResponse {
  dataset_notice: string;
  flagship_example: FlagshipExample;
  model_metrics: {
    split_info: {
      split_method: string;
      train_rows: number;
      test_rows: number;
      train_samples: number;
      test_samples: number;
      sample_id_overlap: number;
      ml_threshold: number;
    };
    rules_only_baseline: MetricBlock;
    ml_model_all_test: MetricBlock;
    ml_on_rule_missed: MetricBlock;
    rules_plus_ml_combined: MetricBlock;
    global_shap_importance: Array<{
      feature: string;
      label: string;
      mean_abs_shap: number;
    }>;
  };
  verdict_impact: {
    by_error_type: ImpactRow[];
    totals: Record<string, number>;
  };
}

export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ExtractedMeasurement {
  parameter: string;
  value: number | null;
  unit: string;
  limit: number | null;
  limit_unit: string;
  raw_text_snippet?: string;
  confidence?: number;
  bbox?: BoundingBox | null;
}

export interface ReportUploadResponse {
  report_id: string;
  filename: string;
  extraction_mode: string;
  has_preview_image?: boolean;
  preview_url?: string | null;
  status: string;
  extracted: {
    sample_id: string;
    food_type: string;
    lab_name: string;
    report_date: string;
    records: ExtractedMeasurement[];
  };
  notice: string;
}

export interface LimitCheckResponse {
  report_id: string;
  sample_id: string;
  overall_verdict: string;
  records: Array<{
    parameter: string;
    value: number | null;
    unit: string;
    limit: number | null;
    limit_unit: string;
    citation: string;
    is_official_fssai: boolean;
    normalized_value: number | null;
    deterministic_verdict: string;
    rule_flagged: boolean;
    rule_flags: string[];
  }>;
}

export interface ReviewResponse {
  report_id: string;
  sample_id: string;
  food_type: string;
  reviewer_name: string;
  reviewer_notes: string;
  overall_verdict: string;
  max_ml_risk_score: number;
  records: Array<{
    parameter: string;
    value: number | null;
    unit: string;
    limit: number | null;
    limit_unit: string;
    citation: string;
    is_official_fssai: boolean;
    normalized_value: number | null;
    deterministic_verdict: string;
    rule_flagged: boolean;
    rule_flags: string[];
    ml_risk_score: number;
    ml_flagged: boolean;
    shap_top_drivers: ShapDriver[];
    sensitivity_impact: {
      if_0_1x_decimal_shift: string;
      if_10x_decimal_shift: string;
      flips_unsafe_to_safe_on_0_1x: boolean;
      flips_safe_to_unsafe_on_10x: boolean;
    };
  }>;
}

export interface CsvValidationResponse {
  batch_id: string;
  filename: string;
  summary: {
    total_rows: number;
    unsafe_count: number;
    safe_count: number;
    invalid_or_indeterminate_count: number;
    rule_flagged_count: number;
    ml_flagged_count: number;
    rule_missed_ml_flagged_count: number;
  };
  records: Array<{
    sample_id: string;
    food_type: string;
    parameter: string;
    value: number | null;
    unit: string;
    limit: number | null;
    limit_unit: string;
    citation: string;
    deterministic_verdict: string;
    rule_flagged: boolean;
    rule_flags: string[];
    ml_risk_score: number;
    ml_flagged: boolean;
    shap_top_drivers: ShapDriver[];
  }>;
  truncated: boolean;
}

export interface AuditLogRow {
  id: number;
  created_at: string;
  session_id: string;
  stage: string;
  sample_id: string;
  actor: string;
  verdict: string;
  ml_risk_score: number | null;
  rule_flags: string[];
  payload: Record<string, unknown>;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || JSON.stringify(err);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchOverview(): Promise<OverviewResponse> {
  return handleJson(await fetch("/api/overview"));
}

export async function fetchSampleCertificates(): Promise<{
  samples: Array<{ id: string; title: string; filename: string; text: string }>;
}> {
  return handleJson(await fetch("/api/sample-certificates"));
}

export async function fetchSampleCertificatePdf(sampleId: string, filename: string): Promise<File> {
  const res = await fetch(`/api/sample-certificates/${encodeURIComponent(sampleId)}/pdf`);
  if (!res.ok) {
    throw new Error(`Could not load sample PDF (${res.status})`);
  }
  const blob = await res.blob();
  return new File([blob], filename.replace(/\.txt$/i, ".pdf"), { type: "application/pdf" });
}

export async function uploadReportFile(file: File): Promise<ReportUploadResponse> {
  const fd = new FormData();
  fd.append("file", file);
  return handleJson(await fetch("/api/reports/upload", { method: "POST", body: fd }));
}

export async function checkReportLimits(
  reportId: string,
  payload: {
    sample_id: string;
    food_type: string;
    reviewer_name: string;
    reviewer_notes: string;
    records: ExtractedMeasurement[];
  }
): Promise<LimitCheckResponse> {
  return handleJson(
    await fetch(`/api/reports/${encodeURIComponent(reportId)}/check-limits`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function scoreReportAnomalies(
  reportId: string,
  payload: {
    sample_id: string;
    food_type: string;
    reviewer_name: string;
    reviewer_notes: string;
    records: ExtractedMeasurement[];
  }
): Promise<ReviewResponse> {
  return handleJson(
    await fetch(`/api/reports/${encodeURIComponent(reportId)}/score-anomalies`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function submitHumanReview(
  reportId: string,
  payload: {
    sample_id: string;
    food_type: string;
    reviewer_name: string;
    reviewer_notes: string;
    records: ExtractedMeasurement[];
  }
): Promise<ReviewResponse> {
  return handleJson(
    await fetch(`/api/reports/${encodeURIComponent(reportId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function validateCsvFile(file: File): Promise<CsvValidationResponse> {
  const fd = new FormData();
  fd.append("file", file);
  return handleJson(await fetch("/api/csv/validate", { method: "POST", body: fd }));
}

export async function fetchLimits(): Promise<{
  notice: string;
  limits: Array<{
    food_type: string;
    parameter: string;
    limit: number;
    unit: string;
    citation: string;
    is_official_fssai: boolean;
  }>;
}> {
  return handleJson(await fetch("/api/limits"));
}

export async function fetchExtractionBenchmark(): Promise<{
  accuracy: Record<string, number | string>;
}> {
  return handleJson(await fetch("/api/extraction-benchmark"));
}

export async function fetchAuditLogs(): Promise<{ logs: AuditLogRow[] }> {
  return handleJson(await fetch("/api/audit-logs?limit=60"));
}

export interface QuickCheckResponse {
  food_type: string;
  parameter: string;
  reported_value: number;
  reported_unit: string;
  normalized_value: number | null;
  limit: number;
  limit_unit: string;
  pct_of_limit: number | null;
  citation: string;
  is_official_fssai: boolean;
  verdict: string;
  sensitivity: Array<{
    scenario: string;
    test_value: number;
    test_unit: string;
    normalized_value: number | null;
    verdict: string;
  }>;
}

export async function runQuickCheck(payload: {
  food_type: string;
  parameter: string;
  value: number;
  unit: string;
  sample_id?: string;
  save_to_audit?: boolean;
}): Promise<QuickCheckResponse> {
  return handleJson(
    await fetch("/api/quick-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}
