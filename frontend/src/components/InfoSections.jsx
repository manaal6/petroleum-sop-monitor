const steps = [
  {
    title: "Upload",
    body: "The clip is probed for duration, frame rate and size. Bay zones drawn on the preview are scaled to the clip before rules run.",
  },
  {
    title: "Sample",
    body: "One frame every half second is resized to 960 px and passed to the detector. Audio is ignored.",
  },
  {
    title: "Read",
    body: "YOLO11m marks eight classes. A tracker smooths presence and movement so one bad frame does not raise an alert.",
  },
  {
    title: "Write",
    body: "Configured rules fire on sustained conditions. Each finding keeps its timestamp, evidence frame, confidence and state snapshot.",
  },
];

export function HowItReads({ info }) {
  const cap = Number(info?.demo_max_seconds || 0);
  const interval = info?.sample_interval_s ?? 0.5;
  const imgsz = info?.imgsz ?? 640;
  const firstStep = cap > 0
    ? `The clip is probed for duration, frame rate and size, then capped at the first ${cap} seconds for this configuration.`
    : "The clip is probed for duration, frame rate and size, then read for its full length. Bay zones drawn on the preview are scaled to the clip before rules run.";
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
              Tanker and person are reliable. Clamp and discharge classes are not, and are reported honestly
              rather than hidden. When client footage is provided, the model is trained and validated on
              that site's footage, and clamp and discharge will be verified before alerts are trusted.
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
          <p className="kicker">04 / Demo note</p>
          <h2 id="limits-title">A note on this demo</h2>
        </div>
        <div className="scope-note">
          <p className="scope-note__lead">This demo is a general model on CPU.</p>
          <p className="scope-note__body">
            It is a general model for petrol pump unloading bays and this public demo is deliberately
            CPU-only. When client footage is provided, the model is trained specifically for that site and
            production runs on GPU for live monitoring.
          </p>
          <p className="scope-note__close">
            The limitations are due to this demo setup. On client footage, they are solved by a
            site-specific model and GPU deployment.
          </p>
        </div>
      </div>
    </section>
  );
}
