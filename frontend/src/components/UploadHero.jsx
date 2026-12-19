import { useEffect, useRef, useState } from "react";
import { ArrowRight, FileVideo2, Loader2, Undo2, UploadCloud, X } from "lucide-react";
import { fmtBytes, stateLabel } from "../lib/format";

const ZONE_NAMES = ["restricted_zone", "pump_zone"];
const EMPTY_ZONES = { restricted_zone: [], pump_zone: [] };
const clamp01 = (value) => Math.min(1, Math.max(0, value));

const extOf = (name) => {
  const found = (name || "").toLowerCase().match(/\.[a-z0-9]+$/);
  return found ? found[0] : "";
};

export default function UploadHero({ info, onUpload }) {
  const [file, setFile] = useState(null);
  const [meta, setMeta] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [zones, setZones] = useState(EMPTY_ZONES);
  const [activeZone, setActiveZone] = useState("restricted_zone");
  const inputRef = useRef(null);
  const urlRef = useRef(null);

  useEffect(
    () => () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    },
    []
  );

  const accept = (picked) => {
    setError("");
    if (!picked) return;
    const ext = extOf(picked.name);
    const allowed = info?.extensions || [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"];
    if (!allowed.includes(ext)) {
      setError(`That file type (${ext || "unknown"}) is not read here. Allowed: ${allowed.join(", ")}.`);
      return;
    }
    if (info && picked.size > info.max_upload_mb * 1024 * 1024) {
      setError(`That clip is ${fmtBytes(picked.size)}. The demo limit is ${info.max_upload_mb} MB.`);
      return;
    }
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const url = URL.createObjectURL(picked);
    urlRef.current = url;
    setMeta(null);
    setZones(EMPTY_ZONES);
    setFile(picked);
    const probe = document.createElement("video");
    probe.preload = "metadata";
    probe.src = url;
    probe.onloadedmetadata = () => {
      setMeta({
        duration: Number.isFinite(probe.duration) ? probe.duration : 0,
        width: probe.videoWidth,
        height: probe.videoHeight,
      });
    };
    probe.onerror = () => {
      setMeta({ unreadable: true });
    };
  };

  const clear = () => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = null;
    setFile(null);
    setMeta(null);
    setZones(EMPTY_ZONES);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  };

  const addZonePoint = (event) => {
    if (!meta?.width || busy) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = clamp01((event.clientX - rect.left) / rect.width);
    const y = clamp01((event.clientY - rect.top) / rect.height);
    setError("");
    setZones((prev) => ({
      ...prev,
      [activeZone]: [...prev[activeZone], [Number(x.toFixed(4)), Number(y.toFixed(4))]],
    }));
  };

  const removeLastPoint = (name) => {
    setZones((prev) => ({ ...prev, [name]: prev[name].slice(0, -1) }));
  };

  const clearZone = (name) => {
    setZones((prev) => ({ ...prev, [name]: [] }));
  };

  const submit = async () => {
    if (!file || busy) return;
    const partial = ZONE_NAMES.find((name) => zones[name].length > 0 && zones[name].length < 3);
    if (partial) {
      setError(`${stateLabel(partial)} needs at least 3 points, or clear it before running the analysis.`);
      return;
    }
    const drawnZones = {};
    for (const name of ZONE_NAMES) {
      if (zones[name].length >= 3) drawnZones[name] = zones[name];
    }
    setBusy(true);
    setError("");
    const message = await onUpload(file, { zones: drawnZones });
    if (message) setError(message);
    setBusy(false);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    accept(event.dataTransfer?.files?.[0]);
  };

  return (
    <section className="hero" id="new-entry" aria-labelledby="hero-title">
      <div className="page hero__grid">
        <div className="hero__copy">
          <p className="kicker kicker--accent">
            <span className="kicker__bar" aria-hidden="true" />
            Unloading bay / SOP compliance
          </p>
          <h1 id="hero-title">
            Unloading compliance,
            <br />
            <span className="hero__accent">checked frame by frame.</span>
          </h1>
          <p className="hero__lede">
            Upload CCTV from a fuel-tanker unloading bay. The system reads tankers, people, grounding
            clamps, extinguishers and hoses, then flags sustained SOP violations with the exact
            timestamp and evidence frame.
          </p>
          <p className="hero__classes mono">
            <span>DETECTS</span> TANKER · PERSONNEL · GROUNDING CLAMP · EXTINGUISHER · DISCHARGE HOSE
          </p>

          <div className="upload" aria-describedby="upload-note">
            <div className="panel-head">
              <span>Input / upload clip</span>
              <span className="mono">{info ? `${info.max_upload_mb} MB max` : "MP4 · MOV · MKV · WEBM"}</span>
            </div>
            <div
              className={`dropzone${dragging ? " dropzone--over" : ""}${file ? " dropzone--filled" : ""}`}
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              <input
                ref={inputRef}
                id="clip-input"
                className="visually-hidden"
                type="file"
                accept={(info?.extensions || [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"]).join(",") + ",video/*"}
                onChange={(event) => accept(event.target.files?.[0])}
              />

              {!file ? (
                <div className="dropzone__empty">
                  <span className="dropzone__icon" aria-hidden="true">
                    <UploadCloud size={24} strokeWidth={1.8} />
                  </span>
                  <div>
                    <p className="dropzone__title">Drop unloading footage here</p>
                    <p className="dropzone__sub">
                      or{" "}
                      <label className="inline-label" htmlFor="clip-input">
                        select a file
                      </label>{" "}
                      from this device
                    </p>
                  </div>
                </div>
              ) : (
                <div className="file-sheet">
                  <div className="file-sheet__head">
                    <span className="file-sheet__icon" aria-hidden="true">
                      <FileVideo2 size={20} strokeWidth={1.8} />
                    </span>
                    <div className="file-sheet__id">
                      <p className="file-sheet__name">{file.name}</p>
                      <p className="file-sheet__meta">
                        {fmtBytes(file.size)}
                        {meta?.duration
                          ? ` · ${meta.duration.toFixed(1)} s · ${meta.width}×${meta.height}`
                          : meta?.unreadable
                            ? " · video details read on the server"
                            : " · reading metadata…"}
                      </p>
                    </div>
                    <button type="button" className="icon-btn" onClick={clear} aria-label="Remove selected clip">
                      <X size={18} aria-hidden="true" />
                    </button>
                  </div>
                  <div className="file-sheet__actions">
                    <button type="button" className="btn btn--primary" onClick={submit} disabled={busy} aria-busy={busy}>
                      {busy ? <Loader2 size={17} className="spin" aria-hidden="true" /> : <ArrowRight size={17} aria-hidden="true" />}
                      {busy ? "Uploading clip" : "Run analysis"}
                    </button>
                    <span className="file-sheet__hint">
                      {info?.demo_max_seconds > 0 ? `First ${info.demo_max_seconds} s` : "Full clip"} · one frame
                      every {info?.sample_interval_s ?? 0.5} s
                    </span>
                  </div>
                  {meta?.width > 0 && (
                    <div className="zone-calibrator">
                      <div className="zone-calibrator__head">
                        <div>
                          <p className="zone-calibrator__title">Bay zones (optional)</p>
                          <p className="zone-calibrator__sub">
                            Click the frame to trace an area. Zone rules stay silent when no area is drawn.
                          </p>
                        </div>
                        <div className="zone-calibrator__tabs" role="tablist" aria-label="Zone to draw">
                          {ZONE_NAMES.map((name) => (
                            <button
                              key={name}
                              type="button"
                              role="tab"
                              aria-selected={activeZone === name}
                              className={`zone-tab${activeZone === name ? " zone-tab--active" : ""}`}
                              onClick={() => setActiveZone(name)}
                            >
                              {stateLabel(name)}
                              <span className="mono">{zones[name].length}</span>
                            </button>
                          ))}
                        </div>
                      </div>
                      <div className="zone-stage">
                        <video
                          src={urlRef.current || undefined}
                          muted
                          playsInline
                          preload="metadata"
                          aria-label="Selected clip preview for drawing bay zones"
                        />
                        <svg
                          className="zone-stage__overlay"
                          viewBox="0 0 1 1"
                          preserveAspectRatio="none"
                          onClick={addZonePoint}
                          role="img"
                          aria-label={`Draw ${stateLabel(activeZone)} polygon`}
                        >
                          {ZONE_NAMES.map((name) => {
                            const points = zones[name];
                            if (!points.length) return null;
                            const coords = points.map(([x, y]) => `${x},${y}`).join(" ");
                            return (
                              <g key={name} className={`zone-shape zone-shape--${name}`}>
                                {points.length >= 3 ? (
                                  <polygon points={coords} vectorEffect="non-scaling-stroke" />
                                ) : (
                                  <polyline points={coords} vectorEffect="non-scaling-stroke" />
                                )}
                                {points.map(([x, y], index) => (
                                  <circle key={`${name}-${index}`} cx={x} cy={y} r="0.01" />
                                ))}
                              </g>
                            );
                          })}
                        </svg>
                      </div>
                      <div className="zone-calibrator__actions">
                        <span className="zone-calibrator__status">
                          {zones[activeZone].length >= 3
                            ? `${stateLabel(activeZone)} area active (${zones[activeZone].length} points)`
                            : `${stateLabel(activeZone)}: click ${
                                3 - zones[activeZone].length || 3
                              } more point${3 - zones[activeZone].length === 1 ? "" : "s"} to close the area`}
                        </span>
                        <button
                          type="button"
                          className="text-btn zone-calibrator__btn"
                          onClick={() => removeLastPoint(activeZone)}
                          disabled={!zones[activeZone].length}
                        >
                          <Undo2 size={14} aria-hidden="true" />
                          Undo point
                        </button>
                        <button
                          type="button"
                          className="text-btn zone-calibrator__btn"
                          onClick={() => clearZone(activeZone)}
                          disabled={!zones[activeZone].length}
                        >
                          Clear area
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <p className="upload__note" id="upload-note">
              MP4 / MOV / MKV / WEBM · up to {info?.max_upload_mb ?? 250} MB · clips are read on this
              server and stored in their job folder.
            </p>
            {error && (
              <p className="form-error" role="alert">
                {error}
              </p>
            )}
          </div>
        </div>

        <aside className="specimen" aria-label="Reference finding from a real test run">
          <div className="specimen__head">
            <div>
              <p className="kicker">Reference finding</p>
              <h2 className="specimen__title">Grounding check unverified</h2>
            </div>
            <span className="specimen__tag">SAMPLE RUN</span>
          </div>
          <figure className="specimen__figure">
            <img
              src="/static/specimen.jpg"
              alt="Annotated frame from a 15-second tanker unloading clip with detection boxes and a flagged grounding check."
            />
            <figcaption className="specimen__caption">Annotated output frame · test station clip</figcaption>
          </figure>
          <dl className="specimen__data">
            <div>
              <dt>Timestamp</dt>
              <dd className="mono">00:14.5</dd>
            </div>
            <div>
              <dt>Rule</dt>
              <dd>Grounding state unverified</dd>
            </div>
            <div>
              <dt>Confidence</dt>
              <dd className="mono">0.78</dd>
            </div>
          </dl>
          <div className="specimen__foot">
            <span className="specimen__verdict">Pending review</span>
            <span className="mono">1 rule flag · 8-class model</span>
          </div>
          <p className="specimen__note">
            Reference output from a real run, not a mock-up. Evidence frames and state snapshots are
            stored with each finding.
          </p>
        </aside>
      </div>
    </section>
  );
}
