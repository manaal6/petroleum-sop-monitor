import { useEffect, useRef, useState } from "react";
import { ArrowRight, FolderOpen, Link2, Loader2, Undo2, Upload, X } from "lucide-react";
import { fmtBytes, stateLabel } from "../lib/format";

const ZONE_NAMES = ["restricted_zone", "pump_zone"];
const EMPTY_ZONES = { restricted_zone: [], pump_zone: [] };
const clamp01 = (value) => Math.min(1, Math.max(0, value));

const extOf = (name) => {
  const found = (name || "").toLowerCase().match(/\.[a-z0-9]+$/);
  return found ? found[0] : "";
};

export default function UploadHero({ info, onUpload, onUploadStream }) {
  const [files, setFiles] = useState([]);
  const [meta, setMeta] = useState(null);
  const [streamUrl, setStreamUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [zones, setZones] = useState(EMPTY_ZONES);
  const [activeZone, setActiveZone] = useState("restricted_zone");
  const inputRef = useRef(null);
  const folderRef = useRef(null);
  const urlRef = useRef(null);
  const file = files[0] || null;

  useEffect(
    () => () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    },
    []
  );

  const accept = (picked) => {
    setError("");
    const list = Array.from(picked || []).filter(Boolean);
    if (!list.length) return;
    const allowed = info?.extensions || [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"];
    const maxBytes = info ? info.max_upload_mb * 1024 * 1024 : Infinity;
    if (list.length === 1) {
      const one = list[0];
      const ext = extOf(one.name);
      if (!allowed.includes(ext)) {
        setError(`That file type (${ext || "unknown"}) is not read here. Allowed: ${allowed.join(", ")}.`);
        return;
      }
      if (one.size > maxBytes) {
        setError(`That clip is ${fmtBytes(one.size)}. The demo limit is ${info.max_upload_mb} MB.`);
        return;
      }
    }
    const valid = list.filter((pickedFile) => allowed.includes(extOf(pickedFile.name)) && pickedFile.size <= maxBytes);
    if (!valid.length) {
      setError(
        `No supported video files under the ${info?.max_upload_mb ?? "demo"} MB limit were found in that selection.`
      );
      return;
    }
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const url = URL.createObjectURL(valid[0]);
    urlRef.current = url;
    setMeta(null);
    setZones(EMPTY_ZONES);
    setFiles(valid);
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
    setFiles([]);
    setMeta(null);
    setZones(EMPTY_ZONES);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
    if (folderRef.current) folderRef.current.value = "";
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

  const zonePayload = () => {
    const partial = ZONE_NAMES.find((name) => zones[name].length > 0 && zones[name].length < 3);
    if (partial) {
      setError(`${stateLabel(partial)} needs at least 3 points, or clear it before writing the entry.`);
      return null;
    }
    const drawnZones = {};
    for (const name of ZONE_NAMES) {
      if (zones[name].length >= 3) drawnZones[name] = zones[name];
    }
    return drawnZones;
  };

  const submit = async () => {
    if (!files.length || busy) return;
    const drawnZones = zonePayload();
    if (!drawnZones) return;
    setBusy(true);
    setError("");
    const message = await onUpload(files, { zones: drawnZones });
    if (message) setError(message);
    setBusy(false);
  };

  const submitStream = async () => {
    if (busy) return;
    const value = streamUrl.trim();
    if (!/^(rtsp|rtsps|http|https):\/\/\S+$/i.test(value)) {
      setError("Enter an RTSP, RTSPS, HTTP or HTTPS stream URL.");
      return;
    }
    const drawnZones = zonePayload();
    if (!drawnZones) return;
    setBusy(true);
    setError("");
    const message = await onUploadStream(value, { zones: drawnZones, seconds: info?.stream_seconds });
    if (message) setError(message);
    setBusy(false);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    accept(event.dataTransfer?.files);
  };

  return (
    <section className="hero" id="new-entry" aria-labelledby="hero-title">
      <div className="page hero__grid">
        <div className="hero__copy">
          <p className="kicker">SOP monitoring / tanker unloading</p>
          <h1 id="hero-title">
            The unloading log,
            <br />
            <span className="hero__thin">kept automatically</span>
            <span className="hero__dot">.</span>
          </h1>
          <p className="hero__lede">
            Attach a clip, a folder of clips, or a live RTSP/HTTP stream from an unloading bay. The system reads the
            footage against your rules and writes a timestamped entry with the evidence frame, confidence and current
            state for every suspected violation.
          </p>

          <div className="upload" aria-describedby="upload-note">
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
                multiple
                accept={(info?.extensions || [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"]).join(",") + ",video/*"}
                onChange={(event) => {
                  accept(event.target.files);
                  event.target.value = "";
                }}
              />
              <input
                ref={folderRef}
                id="folder-input"
                className="visually-hidden"
                type="file"
                multiple
                webkitdirectory=""
                directory=""
                onChange={(event) => {
                  accept(event.target.files);
                  event.target.value = "";
                }}
              />

              {!file ? (
                <div className="dropzone__empty">
                  <Upload size={26} strokeWidth={1.6} aria-hidden="true" />
                  <p className="dropzone__title">Drop unloading clips here</p>
                  <p className="dropzone__sub">
                    or{" "}
                    <label className="inline-label" htmlFor="clip-input">
                      choose video(s)
                    </label>{" "}
                    ·{" "}
                    <label className="inline-label" htmlFor="folder-input">
                      choose folder
                    </label>
                  </p>
                </div>
              ) : (
                <div className="file-sheet">
                  <div className="file-sheet__head">
                    <div>
                      <p className="file-sheet__name">
                        {file.name}
                        {files.length > 1 ? ` + ${files.length - 1} more` : ""}
                      </p>
                      <p className="file-sheet__meta">
                        {fmtBytes(files.reduce((total, item) => total + item.size, 0))}
                        {meta?.duration
                          ? ` · ${meta.duration.toFixed(1)} s · ${meta.width}×${meta.height}`
                          : meta?.unreadable
                            ? " · video details read on the server"
                            : " · reading metadata…"}
                        {files.length > 1 ? ` · ${files.length} clips in batch` : ""}
                      </p>
                    </div>
                    <button type="button" className="icon-btn" onClick={clear} aria-label="Remove selected clips">
                      <X size={18} aria-hidden="true" />
                    </button>
                  </div>
                  <div className="file-sheet__actions">
                    <button type="button" className="btn btn--primary" onClick={submit} disabled={busy} aria-busy={busy}>
                      {busy ? <Loader2 size={17} className="spin" aria-hidden="true" /> : <ArrowRight size={17} aria-hidden="true" />}
                      {busy ? `Uploading ${files.length > 1 ? `${files.length} clips` : "clip"}` : "Write entry"}
                    </button>
                    <span className="file-sheet__hint">
                      {info?.demo_max_seconds > 0 ? `First ${info.demo_max_seconds} s` : "Full clip"} · one frame every{" "}
                      {info?.sample_interval_s ?? 0.5} s
                      {files.length > 1 ? " · same zones for batch" : ""}
                    </span>
                  </div>
                  {meta?.width > 0 && (
                    <div className="zone-calibrator">
                      <div className="zone-calibrator__head">
                        <div>
                          <p className="zone-calibrator__title">Bay zones (optional)</p>
                          <p className="zone-calibrator__sub">
                            Click the frame to trace an area. Zone rules stay silent when no area is drawn.
                            {files.length > 1 ? " These zones apply to every clip in the batch." : ""}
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
                            : `${stateLabel(activeZone)}: click ${3 - zones[activeZone].length || 3} more point${
                                3 - zones[activeZone].length === 1 ? "" : "s"
                              } to close the area`}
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

            <div className="stream-entry">
              <div className="stream-entry__head">
                <Link2 size={16} strokeWidth={1.7} aria-hidden="true" />
                <label className="stream-entry__label" htmlFor="stream-url">
                  Or read a live RTSP / HTTP stream
                </label>
              </div>
              <div className="stream-entry__row">
                <input
                  id="stream-url"
                  className="stream-entry__input"
                  type="text"
                  value={streamUrl}
                  onChange={(event) => setStreamUrl(event.target.value)}
                  placeholder="rtsp://user:pass@camera/stream"
                  autoComplete="off"
                  spellCheck="false"
                  disabled={busy}
                />
                <button
                  type="button"
                  className="btn btn--outline btn--small"
                  onClick={submitStream}
                  disabled={busy || !streamUrl.trim()}
                >
                  {busy ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <FolderOpen size={15} aria-hidden="true" />}
                  Read {info?.stream_seconds ?? 15} s
                </button>
              </div>
              <p className="stream-entry__hint">
                Reads one bounded window on the server and writes the same annotated entry and findings. Credentials
                are hidden from the entry name.
              </p>
            </div>

            <p className="upload__note" id="upload-note">
              MP4 / MOV / MKV / WEBM · multi-select or folder · up to {info?.max_upload_mb ?? 250} MB per clip ·
              RTSP/HTTP stream · clip is read on this server and kept in its entry folder.
            </p>
            {error && (
              <p className="form-error" role="alert">
                {error}
              </p>
            )}
          </div>
        </div>

        <aside className="specimen" aria-label="Specimen entry from a test station">
          <div className="specimen__head">
            <p className="kicker">Specimen entry / test station 48</p>
            <span className="specimen__tag">Real run</span>
          </div>
          <figure className="specimen__figure">
            <img
              src="/static/specimen.jpg"
              alt="Annotated frame from a 15-second tanker unloading clip with a supervision check."
            />
          </figure>
          <dl className="specimen__data">
            <div>
              <dt>Time</dt>
              <dd className="mono">00:14.5</dd>
            </div>
            <div>
              <dt>Rule</dt>
              <dd>Supervision rule pending review</dd>
            </div>
            <div>
              <dt>Confidence</dt>
              <dd className="mono">0.78</dd>
            </div>
          </dl>
          <div className="specimen__stamp">
            <span className="stamp stamp--pending">
              <span>Pending review</span>
              <small>1 rule flag</small>
            </span>
          </div>
        </aside>
      </div>
    </section>
  );
}
