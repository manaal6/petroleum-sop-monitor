const steps = [
  {
    title: "Collect",
    body: "A clip, folder batch or bounded RTSP/HTTP stream is probed for duration, frame rate and size. Bay zones drawn on the preview are scaled before rules run.",
  },
  {
    title: "Sample",
    body: "One frame every configured sample interval is resized to the configured input size and passed to the detector. Audio is ignored.",
  },
  {
    title: "Read",
    body: "YOLO11m marks eight classes. A tracker smooths presence and movement so one bad frame does not raise an alert. Findings appear live as rules fire.",
  },
  {
    title: "Write",
    body: "Configured rules fire on sustained conditions. Each finding keeps its timestamp, evidence frame, confidence and state snapshot; optional webhook delivery can notify an external endpoint.",
  },
];

export function HowItReads({ info }) {
  const cap = Number(info?.demo_max_seconds || 0);
  const interval = info?.sample_interval_s ?? 0.5;
  const imgsz = info?.imgsz ?? 640;
  const firstStep = cap > 0
    ? `A clip, folder batch or bounded RTSP/HTTP stream is probed, then limited to the first ${cap} seconds for this configuration.`
    : "A clip, folder batch or bounded RTSP/HTTP stream is probed and read for the configured window. Bay zones drawn on the preview are scaled before rules run.";
  const sampleStep = `One frame every ${interval} s is resized to ${imgsz} px and passed to the detector. Audio is ignored.`;
  return (
    <section className="section how" id="how" aria-labelledby="how-title">
      <div className="page how__grid">
        <div className="how__intro">
          <p className="kicker">03 / Method</p>
          <h2 id="how-title">How a clip is read</h2>
          <p>
            The demo uses the same pipeline as the full product: a general detector, temporal smoothing and a
            configurable rules engine.
          </p>
          <div className="how__metric">
            <p className="how__metric-label mono">Locked 8-class test / held-out stations</p>
            <p className="how__metric-value">
              mAP50 <strong>48.8</strong>
              <span aria-hidden="true"> / </span>
              mAP50-95 <strong>29.5</strong>
            </p>
            <p className="how__metric-note">
              Tanker, personnel and deployed extinguisher are usable for the MVP.
              Grounding clamp and hose-state checks are not part of the MVP; they remain
              review prompts until client footage is provided.
            </p>
          </div>
        </div>

        <ol className="steps">
          {steps.map((step, index) => (
            <li className="step" key={step.title}>
              <span className="step__index mono">{String(index + 1).padStart(2, "0")}</span>
              <h3>{step.title}</h3>
              <p>{index === 0 ? firstStep : index === 1 ? sampleStep : step.body}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}

export function DemoNote() {
  return (
    <section className="section" id="limits" aria-labelledby="limits-title">
      <div className="page">
        <div className="limits__head">
          <p className="kicker">04 / MVP scope</p>
          <h2 id="limits-title">MVP scope</h2>
        </div>
        <div className="scope-note">
          <p className="scope-note__lead">This demo is a general model on CPU for the MVP rules.</p>
          <p className="scope-note__body">
            It is a general model for petrol pump unloading bays and this public demo is deliberately
            CPU-only. The MVP covers supervision and safety rules that the current model can read
            reliably: tanker movement, extinguisher presence, supervision, zone intrusion and fire/smoke.
            Grounding clamp and hose-state checks are not part of the MVP; they remain review prompts
            until client footage is provided.
          </p>
          <p className="scope-note__close">
            Clamp and hose will be solved on client footage by site-specific training and GPU deployment.
          </p>
        </div>
      </div>
    </section>
  );
}
