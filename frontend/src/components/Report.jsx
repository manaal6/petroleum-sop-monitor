import { useEffect, useMemo, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  Download,
  Loader2,
  ScanLine,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import CountUp from "../reactbits/CountUp/CountUp";
import {
  fmtClock,
  fmtDate,
  reviewLabel,
  severityLabel,
  stampFor,
  stateLabel,
  statusLabel,
} from "../lib/format";

function Stamp({ stamp, small = false }) {
  const reduce = useReducedMotion();
  return (
    <motion.div
      className={`stamp stamp--${stamp.tone}${small ? " stamp--small" : ""}`}
      initial={reduce ? false : { opacity: 0, scale: 1.45, rotate: -16 }}
      animate={{ opacity: 1, scale: 1, rotate: -4 }}
      transition={
        reduce ? { duration: 0 } : { type: "spring", stiffness: 240, damping: 18, delay: 0.35 }
      }
      aria-label={`${stamp.label}. ${stamp.note}`}
    >
      <span>{stamp.label}</span>
      <small>{stamp.note}</small>
    </motion.div>
  );
}

function ProgressPanel({ job }) {
  const reduce = useReducedMotion();
  const processed = job.processed || 0;
  const estimated = job.estimated || 0;
  const pct = estimated > 0 ? Math.min(100, Math.round((processed / estimated) * 100)) : 0;

  return (
    <div className="processing" aria-busy="true">
      <div className="processing__top">
        <p className="kicker">Reading frames / CPU inference</p>
        <span className="tag tag--processing">
          <span className="pulse-dot" aria-hidden="true" />
          {statusLabel(job.status)}
        </span>
      </div>
      <div className="processing__count">
        <span className="mono processing__num">{processed}</span>
        <span className="processing__of">of ~{estimated || "—"} frames</span>
      </div>
      <div
        className="progress"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label="Clip read progress"
      >
        <motion.span
          className="progress__fill"
          initial={false}
          animate={{ width: `${pct}%` }}
          transition={reduce ? { duration: 0 } : { duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
        />
      </div>
      <p className="processing__note">
        One frame every {job.settings?.sample_interval_s ?? 0.5} s at {job.settings?.imgsz ?? 640} px. CPU
        inference runs slower than real time in this demo; you can leave this page open.
      </p>
      <dl className="processing__meta">
        <div>
          <dt>Clip</dt>
          <dd>
            {job.source_type === "stream"
              ? `Live stream · ${job.probe?.fps ?? 25} fps`
              : `${job.probe?.width}×${job.probe?.height} · ${job.probe?.fps} fps`}
          </dd>
        </div>
        <div>
          <dt>Read window</dt>
          <dd>
            {job.source_type === "stream"
              ? `${job.analyzed_s || job.settings?.stream_seconds || 15} s live window`
              : `${job.analyzed_s} s${job.trimmed ? ` of ${job.probe?.duration_s} s` : ""}`}
          </dd>
        </div>
        <div>
          <dt>Rules</dt>
          <dd className="mono">upload_demo.yaml</dd>
        </div>
      </dl>
    </div>
  );
}

function Fact({ label, children }) {
  return (
    <div className="fact">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function VideoPanel({ job }) {
  const summary = job.summary || {};
  const processed = summary.frames_processed ?? job.processed ?? 0;
  return (
    <div className="video-panel">
      <div className="video-frame">
        <video
          controls
          playsInline
          preload="auto"
          src={`/api/jobs/${job.id}/video`}
          onLoadedMetadata={(event) => {
            const node = event.currentTarget;
            if (node.duration > 0 && node.currentTime === 0) {
              node.currentTime = Math.min(0.1, node.duration / 2);
            }
          }}
        >
          Your browser cannot play this annotated video. Use the CSV log for the findings.
        </video>
      </div>
      <dl className="facts">
        <Fact label="Frames read">
          <CountUp to={processed} duration={1.1} easing="easeOut" />
        </Fact>
        <Fact label="Clip read">
          <CountUp to={job.analyzed_s || 0} decimals={1} suffix=" s" duration={1.1} easing="easeOut" />
        </Fact>
        <Fact label="Sample step">
          <CountUp to={job.settings?.sample_interval_s ?? 0.5} decimals={1} suffix=" s" duration={1.1} easing="easeOut" />
        </Fact>
        <Fact label="Processing">
          <CountUp to={summary.processing_s || 0} decimals={1} suffix=" s" duration={1.2} easing="easeOut" />
        </Fact>
      </dl>
      <p className="method-line">
        {summary.model_version || "yolo11m-v4-8class"} · rules from upload_demo.yaml · source{" "}
        <span className="mono">{job.filename}</span>
      </p>
    </div>
  );
}

function Lightbox({ image, onClose }) {
  useEffect(() => {
    const onKey = (event) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [onClose]);

  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label="Evidence frame" onClick={onClose}>
      <button type="button" className="lightbox__close" onClick={onClose} aria-label="Close evidence frame" autoFocus>
        <X size={22} aria-hidden="true" />
      </button>
      <img src={image.src} alt={image.alt} onClick={(event) => event.stopPropagation()} />
    </div>
  );
}

function FindingRow({ alert, index, jobId, onChanged, openImage }) {
  const reduce = useReducedMotion();
  const [note, setNote] = useState("");
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [verdict, setVerdict] = useState(null);

  const review = async (status) => {
    setPending(status);
    setError("");
    try {
      const params = new URLSearchParams({ status, note });
      const res = await fetch(`/api/jobs/${jobId}/alerts/${alert.id}/review?${params}`, { method: "PATCH" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "The review could not be saved.");
      }
      await onChanged();
    } catch (err) {
      setError(err.message || "The review could not be saved.");
    } finally {
      setPending("");
    }
  };

  const verify = async () => {
    setPending("verify");
    setError("");
    try {
      const res = await fetch(`/api/jobs/${jobId}/alerts/${alert.id}/verify?apply=true`, { method: "POST" });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.detail || "The vision check is unavailable right now.");
      }
      setVerdict(body);
      await onChanged();
    } catch (err) {
      setError(err.message || "The vision check is unavailable right now.");
    } finally {
      setPending("");
    }
  };

  const reviewTone = alert.review_status === "confirmed" ? "confirmed" : alert.review_status === "dismissed" ? "dismissed" : "pending";
  const states = Object.entries(alert.states || {}).filter(([, value]) => typeof value === "boolean");

  return (
    <motion.article
      className="alert-row"
      aria-labelledby={`alert-${alert.id}-title`}
      initial={reduce ? false : { opacity: 0, clipPath: "inset(0 0 100% 0)" }}
      animate={{ opacity: 1, clipPath: "inset(0 0 0% 0)" }}
      transition={{ duration: 0.5, delay: 0.18 + index * 0.09, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="alert-row__head">
        <span className="alert-row__index mono">{String(index + 1).padStart(2, "0")}</span>
        <span className="alert-row__time mono">{fmtClock(alert.timestamp)}</span>
        <span className={`tag tag--${alert.severity}`}>
          <AlertTriangle size={13} strokeWidth={2} aria-hidden="true" />
          {severityLabel(alert.severity)}
        </span>
        <span className={`review review--${reviewTone}`}>{reviewLabel(alert.review_status)}</span>
      </div>

      <h4 className="alert-row__title" id={`alert-${alert.id}-title`}>
        {(alert.rule_name || alert.rule_id).replace(" - ", " — ")}
      </h4>
      <p className="alert-row__meta mono">
        confidence {Number(alert.confidence || 0).toFixed(2)} · frame {alert.frame_id} · {alert.rule_id}
      </p>

      {(alert.screenshot_url || alert.crop_url) && (
        <div className="evidence">
          {alert.screenshot_url && (
            <button
              type="button"
              className="evidence__btn evidence__btn--wide"
              onClick={() =>
                openImage({
                  src: alert.screenshot_url,
                  alt: `Evidence frame for ${alert.rule_name} at ${fmtClock(alert.timestamp)}`,
                })
              }
            >
              <img loading="lazy" src={alert.screenshot_url} alt={`Evidence frame for ${alert.rule_name}`} />
              <span>Open evidence frame</span>
            </button>
          )}
          {alert.crop_url && (
            <button
              type="button"
              className="evidence__btn evidence__btn--tight"
              onClick={() =>
                openImage({
                  src: alert.crop_url,
                  alt: `Context crop for ${alert.rule_name} at ${fmtClock(alert.timestamp)}`,
                })
              }
            >
              <img loading="lazy" src={alert.crop_url} alt={`Context crop for ${alert.rule_name}`} />
              <span>Crop</span>
            </button>
          )}
        </div>
      )}

      {states.length > 0 && (
        <div className="states">
          <p className="states__label">State at flag</p>
          <dl className="states__grid">
            {states.map(([key, value]) => (
              <div key={key}>
                <dt>{stateLabel(key)}</dt>
                <dd className={value ? "is-yes" : "is-no"}>
                  {value ? <Check size={13} strokeWidth={2.4} aria-hidden="true" /> : <X size={13} strokeWidth={2.4} aria-hidden="true" />}
                  {value ? "yes" : "no"}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {alert.review_note && <p className="alert-row__review-note">Note: {alert.review_note}</p>}

      <div className="alert-row__actions">
        <label className="visually-hidden" htmlFor={`note-${alert.id}`}>
          Reviewer note for {alert.rule_name}
        </label>
        <input
          id={`note-${alert.id}`}
          className="note-input"
          type="text"
          value={note}
          onChange={(event) => setNote(event.target.value)}
          placeholder="Reviewer note (optional)"
        />
        <div className="alert-row__buttons">
          <button
            type="button"
            className="btn btn--primary btn--small"
            onClick={() => review("confirmed")}
            disabled={Boolean(pending)}
            aria-busy={pending === "confirmed"}
          >
            {pending === "confirmed" ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <Check size={15} aria-hidden="true" />}
            Confirm violation
          </button>
          <button
            type="button"
            className="btn btn--outline btn--small"
            onClick={() => review("dismissed")}
            disabled={Boolean(pending)}
            aria-busy={pending === "dismissed"}
          >
            {pending === "dismissed" ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <X size={15} aria-hidden="true" />}
            Dismiss
          </button>
          <button
            type="button"
            className="btn btn--outline btn--small"
            onClick={verify}
            disabled={Boolean(pending)}
            aria-busy={pending === "verify"}
          >
            {pending === "verify" ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <Sparkles size={15} aria-hidden="true" />}
            AI second read
          </button>
        </div>
      </div>

      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}

      {verdict && (
        <div className="verdict" role="status">
          <p className="verdict__label">Vision re-check</p>
          <p>
            Grounding clamp: <strong>{verdict.verdict?.clamp || "unknown"}</strong> · confidence{" "}
            <span className="mono">{Number(verdict.verdict?.confidence || 0).toFixed(2)}</span>
          </p>
          {verdict.verdict?.reason && <p>{verdict.verdict.reason}</p>}
          <p className="mono verdict__meta">
            {verdict.verdict?.model} · {verdict.verdict?.latency_s}s
            {verdict.applied ? " · applied to review" : ""}
          </p>
        </div>
      )}
    </motion.article>
  );
}

export default function Report({ job, alerts, onRefreshAlerts, onNewEntry, onJobsChanged }) {
  const [lightbox, setLightbox] = useState(null);
  const stamp = useMemo(() => stampFor(alerts, job.status), [alerts, job.status]);
  const done = job.status === "done";
  const error = job.status === "error";
  const live = !done && !error;
  const summary = job.summary || {};

  const refresh = async () => {
    await onRefreshAlerts();
    await onJobsChanged();
  };

  return (
    <section className="section entry" id="entry" aria-labelledby="entry-title">
      <div className="page">
        <div className="entry__bar">
          <button type="button" className="text-btn" onClick={onNewEntry}>
            <ArrowLeft size={16} aria-hidden="true" />
            New entry
          </button>
          <p className="kicker mono">Entry / {job.id}</p>
        </div>

        <div className="entry__head">
          <div>
            <h2 id="entry-title" className="entry__title">
              {job.filename}
            </h2>
            <p className="entry__meta">
              {fmtDate(job.created_at)} ·{" "}
              {job.source_type === "stream"
                ? `${job.analyzed_s || job.settings?.stream_seconds || 15} s live read · stream`
                : `${job.analyzed_s} s read${job.trimmed ? ` of ${job.probe?.duration_s} s` : ""} · ${job.probe?.width}×${job.probe?.height} · ${job.probe?.fps} fps`}
            </p>
          </div>
          <Stamp stamp={stamp} />
        </div>

        {error && (
          <div className="job-error" role="alert">
            <AlertTriangle size={20} aria-hidden="true" />
            <div>
              <p className="job-error__title">This clip could not be read.</p>
              <p className="mono">{job.error || "Unknown pipeline error."}</p>
              <p>Try a shorter MP4 or MOV clip, then write a new entry.</p>
            </div>
          </div>
        )}

        <div className="entry__grid">
          <div className="entry__main">
            {done ? <VideoPanel job={job} /> : !error ? <ProgressPanel job={job} /> : null}
          </div>

          <aside className="entry__side" aria-label="Findings">
            <div className="findings__bar">
              <h3 className="findings__title">Findings</h3>
              <span className="findings__count mono" aria-live="polite">
                {done
                  ? `${alerts.length} flag${alerts.length === 1 ? "" : "s"}`
                  : alerts.length > 0
                    ? `${alerts.length} live flag${alerts.length === 1 ? "" : "s"}`
                    : "reading"}
              </span>
              {done && (
                <a className="btn btn--outline btn--small findings__csv" href={`/api/jobs/${job.id}/events.csv`}>
                  <Download size={15} aria-hidden="true" />
                  CSV log
                </a>
              )}
            </div>

            {!done && !error && alerts.length === 0 && (
              <div className="findings__pending">
                <ScanLine size={22} strokeWidth={1.6} aria-hidden="true" />
                <p>Findings are written as rules fire and appear here while the clip is still being read.</p>
              </div>
            )}

            {done && alerts.length === 0 && (
              <div className="findings__empty">
                <ShieldCheck size={26} strokeWidth={1.5} aria-hidden="true" />
                <p className="findings__empty-title">No rule fired on the frames read.</p>
                <p>
                  That is not proof the procedure was followed. These MVP rules have known
                  limits; see the demo note.
                </p>
              </div>
            )}

            {(done || alerts.length > 0) &&
              alerts.map((alert, index) => (
                <FindingRow
                  key={alert.id}
                  alert={alert}
                  index={index}
                  jobId={job.id}
                  onChanged={refresh}
                  openImage={setLightbox}
                />
              ))}

            {live && alerts.length > 0 && (
              <p className="findings__footer">
                Live findings update as rules fire. The annotated video and CSV appear when this read finishes.
              </p>
            )}

            {done && (
              <p className="findings__footer">
                Review status, notes and evidence are stored with this entry.{" "}
                {summary.alerts_by_rule && Object.keys(summary.alerts_by_rule).length > 0
                  ? `Rules fired: ${Object.entries(summary.alerts_by_rule)
                      .map(([rule, count]) => `${rule} ×${count}`)
                      .join(", ")}.`
                  : ""}
              </p>
            )}
          </aside>
        </div>
      </div>
      {lightbox && <Lightbox image={lightbox} onClose={() => setLightbox(null)} />}
    </section>
  );
}
