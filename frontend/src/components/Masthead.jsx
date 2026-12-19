import { ShieldCheck } from "lucide-react";

export default function Masthead({ info, hasEntry, onNewEntry }) {
  return (
    <header className="masthead">
      <div className="page masthead__inner">
        <a className="brand" href="#top" aria-label="Petroleum Station SOP Monitor Duty Log, back to top">
          <span className="brand__mark" aria-hidden="true">
            G
          </span>
          <span className="brand__text">
            <strong>Petroleum Station SOP Monitor</strong>
            <span>SOP Duty Log</span>
          </span>
        </a>

        <nav className="masthead__nav" aria-label="Page sections">
          <button type="button" className="masthead__link" onClick={onNewEntry}>
            New entry
          </button>
          {hasEntry && <a href="#entry">Current entry</a>}
          <a href="#how">How it reads</a>
          <a href="#limits">Known limits</a>
        </nav>

        <p className="masthead__status">
          <ShieldCheck size={15} strokeWidth={1.8} aria-hidden="true" />
          <span className="status-dot" data-live={info ? "on" : "off"} aria-hidden="true" />
          <span>
            {info
              ? `${info.model} · ${info.classes.length} classes · ${
                  info.inference_backend === "onnx" ? "ONNX" : "CPU"
                }`
              : "Detector · CPU"}
          </span>
        </p>
      </div>
    </header>
  );
}
