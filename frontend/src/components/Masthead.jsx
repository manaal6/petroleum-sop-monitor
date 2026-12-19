import { Activity } from "lucide-react";

export default function Masthead({ info, hasEntry, onNewEntry }) {
  const online = Boolean(info);
  const backend = info?.inference_backend === "onnx" ? "ONNX" : "PYTORCH";
  return (
    <header className="masthead">
      <div className="page masthead__inner">
        <a className="brand" href="#top" aria-label="Petroleum Station SOP Monitor, back to top">
          <span className="brand__mark" aria-hidden="true">
            G
          </span>
          <span className="brand__text">
            <strong>Petroleum SOP Monitor</strong>
            <span>Unloading bay / compliance</span>
          </span>
        </a>

        <nav className="masthead__nav" aria-label="Page sections">
          <button type="button" className="masthead__link" onClick={onNewEntry}>
            New analysis
          </button>
          {hasEntry && <a href="#entry">Current run</a>}
          <a href="#recent">Register</a>
          <a href="#how">Pipeline</a>
          <a href="#limits">Limits</a>
        </nav>

        <p className="masthead__status" data-live={online ? "on" : "off"}>
          <Activity size={15} strokeWidth={1.9} aria-hidden="true" />
          <span className="status-dot" aria-hidden="true" />
          <span>{online ? `ONLINE · ${backend} ${info.imgsz} · ${info.classes.length} CLASSES` : "CONNECTING"}</span>
        </p>
      </div>
    </header>
  );
}
