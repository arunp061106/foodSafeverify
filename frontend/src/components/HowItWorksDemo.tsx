import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState } from "react";

interface DemoScene {
  step: number;
  title: string;
  caption: string;
}

const SCENES: DemoScene[] = [
  {
    step: 1,
    title: "1. Report added",
    caption: "A chilli powder lab certificate is dropped into FoodSafe Verify.",
  },
  {
    step: 2,
    title: "2. Values read",
    caption: "The tool reads the test numbers and places them in a table beside the report.",
  },
  {
    step: 3,
    title: "3. You confirm",
    caption: "The check pauses so a human reviewer can verify the extracted numbers.",
  },
  {
    step: 4,
    title: "4. Looks SAFE",
    caption: "Every number is below its limit, so a normal check would wrongly stamp the whole report SAFE.",
  },
  {
    step: 5,
    title: "5. Outlier spotted",
    caption: "FoodSafe Verify flags Aflatoxins (4.2): Cadmium, Lead, and Arsenic are all near 92% of their limits.",
  },
  {
    step: 6,
    title: "6. Typo fixed",
    caption: "Reviewer checks the original report, fixes 4.2 to 42.0, and the result changes SAFE to UNSAFE.",
  },
  {
    step: 7,
    title: "7. Saved",
    caption: "The corrected decision and reviewer note are saved in the review log.",
  },
];

const SCENE_DURATION_MS = 1750;

export function HowItWorksDemo({
  collapsed,
  onToggleCollapse,
}: {
  collapsed: boolean;
  onToggleCollapse: () => void;
}) {
  const prefersReducedMotion = useReducedMotion();
  const [sceneIdx, setSceneIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [sceneProgress, setSceneProgress] = useState(0);
  const elapsedInSceneRef = useRef(0);
  const lastTickRef = useRef<number | null>(null);

  useEffect(() => {
    if (!playing || prefersReducedMotion || collapsed) {
      lastTickRef.current = null;
      return;
    }

    let rafId = 0;
    const tick = (now: number) => {
      if (lastTickRef.current === null) {
        lastTickRef.current = now;
      }
      const dt = now - lastTickRef.current;
      lastTickRef.current = now;
      elapsedInSceneRef.current += dt;

      if (elapsedInSceneRef.current >= SCENE_DURATION_MS) {
        elapsedInSceneRef.current = elapsedInSceneRef.current % SCENE_DURATION_MS;
        setSceneIdx((prev) => (prev + 1) % SCENES.length);
      }
      setSceneProgress(Math.min(1, elapsedInSceneRef.current / SCENE_DURATION_MS));
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, prefersReducedMotion, collapsed]);

  function selectScene(idx: number) {
    elapsedInSceneRef.current = 0;
    setSceneProgress(0);
    setSceneIdx(idx);
  }

  function handleMouseEnter() {
    if (!prefersReducedMotion) setPlaying(true);
  }

  function handleMouseLeave() {
    setPlaying(false);
  }

  function handleStageTap() {
    if (prefersReducedMotion) {
      selectScene((sceneIdx + 1) % SCENES.length);
      return;
    }
    setPlaying((p) => !p);
  }

  const current = SCENES[sceneIdx];
  const overallPercent = ((sceneIdx + sceneProgress) / SCENES.length) * 100;

  if (collapsed) {
    return (
      <div
        className="notice-banner no-print"
        style={{ justifyContent: "space-between", flexWrap: "wrap" }}
      >
        <span>
          <strong>How it works</strong> (Demo with sample data) hidden while you check a report.
        </span>
        <button type="button" className="btn secondary sm" onClick={onToggleCollapse}>
          Show How It Works Demo
        </button>
      </div>
    );
  }

  return (
    <section
      className="demo-panel no-print"
      aria-label="How it works interactive demonstration"
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 10,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span className="tag-pill">Demo with sample data</span>
          <h2 style={{ fontSize: 17 }}>How it works (12-second example)</h2>
          <span style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
            {prefersReducedMotion
              ? "Click any step below"
              : playing
              ? "Playing (move cursor away to pause)"
              : "Move cursor here or press Play"}
          </span>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          {!prefersReducedMotion && (
            <button
              type="button"
              className="btn secondary sm"
              onClick={() => setPlaying((p) => !p)}
              aria-pressed={playing}
            >
              {playing ? "Pause" : "Play"}
            </button>
          )}
          <button type="button" className="btn secondary sm" onClick={onToggleCollapse}>
            Hide
          </button>
        </div>
      </div>

      {/* Interactive Stage */}
      <div
        className="demo-stage"
        onClick={handleStageTap}
        role="region"
        aria-live="polite"
        title="Tap or hover to play/pause walkthrough"
      >
        <AnimatePresence mode="wait">
          <motion.div
            key={current.step}
            initial={{ opacity: 0, y: 5 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -5 }}
            transition={{ duration: 0.2 }}
          >
            {sceneIdx === 0 && (
              <div className="grid-2" style={{ alignItems: "center" }}>
                <div className="card" style={{ padding: 16 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                    <svg width="42" height="42" viewBox="0 0 44 44" aria-hidden="true">
                      <rect x="4" y="2" width="36" height="40" rx="8" fill="#EDE9FE" stroke="#5B46F6" strokeWidth="2" />
                      <line x1="12" y1="14" x2="32" y2="14" stroke="#5B46F6" strokeWidth="2.5" strokeLinecap="round" />
                      <line x1="12" y1="22" x2="28" y2="22" stroke="#7C3AED" strokeWidth="2.5" strokeLinecap="round" />
                      <line x1="12" y1="30" x2="24" y2="30" stroke="#A5B4FC" strokeWidth="2.5" strokeLinecap="round" />
                    </svg>
                    <div>
                      <div style={{ fontWeight: 700 }}>Chilli Powder Certificate (PDF)</div>
                      <div style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>Sample FS-1042 · 4 lab readings</div>
                    </div>
                  </div>
                </div>
                <div
                  style={{
                    borderRadius: 14,
                    border: "2px dashed #5B46F6",
                    background: "#FFFFFF",
                    padding: 16,
                    textAlign: "center",
                  }}
                >
                  <strong style={{ color: "#4330D8" }}>Dropped in &rarr; Reading report</strong>
                  <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 4 }}>
                    Reads numbers without guessing SAFE or UNSAFE
                  </div>
                </div>
              </div>
            )}

            {sceneIdx === 1 && (
              <div className="grid-2">
                <div className="card" style={{ padding: 14 }}>
                  <div className="field-label">Certificate Line</div>
                  <div className="mono" style={{ fontSize: 12, background: "#F8F9FF", padding: 10, borderRadius: 10 }}>
                    <span style={{ background: "#EDE9FE", padding: "2px 6px", borderRadius: 4 }}>
                      Total Aflatoxins | 4.2 ug/kg
                    </span>
                    <br />
                    Cadmium | 0.24 mg/kg
                  </div>
                </div>
                <div className="card" style={{ padding: 14 }}>
                  <div className="field-label">Extracted Values</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", padding: "6px 10px", background: "#F8F9FF", borderRadius: 8 }}>
                      <span>Total Aflatoxins</span>
                      <strong className="mono">4.2 ug/kg</strong>
                    </div>
                    <div style={{ display: "flex", justifyContent: "space-between", padding: "6px 10px", background: "#F8F9FF", borderRadius: 8 }}>
                      <span>Cadmium</span>
                      <strong className="mono">0.24 mg/kg</strong>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {sceneIdx === 2 && (
              <div className="card" style={{ padding: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
                  <div>
                    <span className="tag-pill">Paused for your review</span>
                    <div style={{ fontWeight: 700, marginTop: 6 }}>
                      Reviewer checks extracted numbers before limits are applied
                    </div>
                  </div>
                  <span className="btn sm" style={{ pointerEvents: "none" }}>
                    Confirm Values &rarr;
                  </span>
                </div>
              </div>
            )}

            {sceneIdx === 3 && (
              <div className="card" style={{ padding: 16 }}>
                <div className="field-label">Comparing Values Against Official Limits</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
                      <span>Total Aflatoxins: <strong>4.2</strong> vs limit 30.0 ug/kg</span>
                      <span className="verdict-stamp safe">SAFE</span>
                    </div>
                    <div className="gauge-track">
                      <div className="gauge-fill" style={{ width: "14%", background: "#10B981" }} />
                    </div>
                  </div>
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
                      <span>Cadmium: <strong>0.092</strong> vs limit 0.10 mg/kg</span>
                      <span className="verdict-stamp safe">SAFE</span>
                    </div>
                    <div className="gauge-track">
                      <div className="gauge-fill" style={{ width: "92%", background: "#10B981" }} />
                    </div>
                  </div>
                </div>
              </div>
            )}

            {sceneIdx === 4 && (
              <div className="card" style={{ padding: 16 }}>
                <span className="tag-pill warn">Unusual Value Spotted</span>
                <div style={{ fontWeight: 700, marginTop: 6 }}>
                  Total Aflatoxins (4.2) looks suspiciously low compared to other contaminants in this same sample
                </div>
                <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 4 }}>
                  Even though every line passed as SAFE, Cadmium, Lead, and Arsenic are all at ~92% of their limits —
                  signaling a possible misplaced decimal point in Aflatoxins.
                </div>
              </div>
            )}

            {sceneIdx === 5 && (
              <div className="card" style={{ padding: 16 }}>
                <div className="field-label">Reviewer Fixes Typo &rarr; Verdict Updates</div>
                <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
                  <div style={{ background: "#F0FDF4", border: "1px solid #34D399", padding: "8px 14px", borderRadius: 12 }}>
                    Typed: <strong className="mono">4.2 ug/kg</strong> <span className="verdict-stamp safe">SAFE</span>
                  </div>
                  <strong style={{ fontSize: 18, color: "#5B46F6" }}>&rarr;</strong>
                  <div style={{ background: "#FEF2F2", border: "1px solid #F87171", padding: "8px 14px", borderRadius: 12 }}>
                    Actual: <strong className="mono">42.0 ug/kg</strong> <span className="verdict-stamp unsafe">UNSAFE</span>
                  </div>
                </div>
              </div>
            )}

            {sceneIdx === 6 && (
              <div className="card" style={{ padding: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <div
                    style={{
                      width: 36,
                      height: 36,
                      borderRadius: 10,
                      background: "#10B981",
                      color: "#fff",
                      display: "grid",
                      placeItems: "center",
                      fontWeight: 800,
                    }}
                  >
                    ✓
                  </div>
                  <div>
                    <div style={{ fontWeight: 700 }}>Review Saved to Audit Log</div>
                    <div style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>
                      Final verdict <span className="verdict-stamp unsafe">UNSAFE</span> recorded with reviewer note.
                    </div>
                  </div>
                </div>
              </div>
            )}
          </motion.div>
        </AnimatePresence>
      </div>

      {/* Plain-English Caption + Progress */}
      <div style={{ fontSize: 13.5, marginBottom: 8 }}>
        <strong>Step {current.step} of 7:</strong> {current.caption}
      </div>

      <div className="gauge-track" style={{ height: 6, marginBottom: 10 }}>
        <div
          className="gauge-fill"
          style={{
            width: `${overallPercent}%`,
            background: "var(--gradient-primary)",
            transition: playing ? "none" : "width 180ms ease",
          }}
        />
      </div>

      <div className="demo-progress-track">
        {SCENES.map((s, idx) => (
          <button
            key={s.step}
            type="button"
            className={`demo-step-btn ${idx === sceneIdx ? "active" : idx < sceneIdx ? "passed" : ""}`}
            onClick={() => selectScene(idx)}
          >
            {s.title}
          </button>
        ))}
      </div>
    </section>
  );
}
