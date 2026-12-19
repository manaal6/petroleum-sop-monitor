const steps = [
  {
    title: "Upload",
    body: "The clip is probed for duration, frame rate and size. Bay zones drawn on the preview are scaled to the source clip before rules run.",
  },
  {
    title: "Sample",
    body: "One frame every half second is resized to 640 px and passed to the detector. Audio is ignored.",
  },
  {
    title: "Read",
    body: "YOLO11m detects eight classes. An IoU tracker smooths presence and tanker movement so a single bad frame does not raise an alert.",
  },
  {
    title: "Write",
    body: "Configured rules fire only on sustained conditions. Each finding keeps its timestamp, evidence frame, confidence and state snapshot.",
  },
];

export function HowItReads({ info }) {
  const cap = Number(info?.demo_max_seconds || 0);
  const interval = info?.sample_interval_s ?? 0.5;
  const imgsz = info?.imgsz ?? 640;
  const backend = info?.inference_backend === "onnx" ? "ONNX Runtime" : "PyTorch";
  const firstStep =
    cap > 0
      ? `The clip is probed for duration, frame rate and size, then capped at the first ${cap} seconds for this configuration.`
      : "The clip is probed for duration, frame rate and size, then read for its full length. Bay zones drawn on the preview are scaled to the clip before rules run.";
  const stepBodies = [
    firstStep,
    `One frame every ${interval} s is resized to ${imgsz} px and passed to the detector via ${backend}. Audio is ignored.`,
    steps[2].body,
    steps[3].body,
  ];

  return (
    <section className="section how" id="how" aria-labelledby="how-title">
      <div className="page how__grid">
        <div className="how__intro">
          <p className="kicker">03 / Pipeline</p>
          <h2 id="how-title">How a clip is read</h2>
          <p>
            The demo runs the same pipeline as the full product: a general detector, temporal smoothing
            and a configurable rules engine.
          </p>
          <div className="how__metric">
            <p className="how__metric-label mono">LOCKED 8-CLASS TEST / 6 HELD-OUT STATIONS</p>
            <div className="how__metric-row">
              <div>
                <span>mAP50</span>
                <strong>48.8</strong>
              </div>
              <div>
                <span>mAP50-95</span>
                <strong>29.5</strong>
              </div>
              <div>
                <span>Recall</span>
                <strong>45.2</strong>
              </div>
            </div>
            <p className="how__metric-note">
              Tanker and personnel are reliable. Grounding clamp and discharge hose classes are not, and
              are reported here rather than hidden. A new site needs labelled footage from that site
              before alerts are trusted.
            </p>
          </div>
        </div>

        <ol className="steps">
          {steps.map((step, index) => (
            <li className="step" key={step.title}>
              <span className="step__index mono">{String(index + 1).padStart(2, "0")}</span>
              <h3>{step.title}</h3>
              <p>{stepBodies[index]}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}

export function KnownLimits({ info }) {
  const cap = Number(info?.demo_max_seconds || 0);
  const ephemeral = info?.storage === "ephemeral";
  const fullLength = Boolean(info?.full_length);
  const backend = info?.inference_backend === "onnx" ? "ONNX Runtime at 640 px" : "PyTorch";
  const interval = info?.sample_interval_s ?? 0.5;
  const liveNote =
    cap > 0
      ? `a ${cap} s clip at ${1 / interval} frame/s took about 80-120 s across recent live checks`
      : "the deployed demo takes roughly 5 s per sampled frame on two shared CPU cores";
  const limits = [
    {
      label: "L1",
      title: "Clamp and hose detection are the weak point.",
      body: "Grounding clamp reaches 6.9% AP50 and discharge_disconnected 0.9% on the locked test. That is why grounding is flagged as unverified instead of claiming a missing clamp. Treat those flags as prompts for human review.",
    },
    {
      label: "L2",
      title: "A new site needs local labelled footage.",
      body: "The model was validated on six unseen stations inside the source dataset. External clips are weaker. Do not trust alerts on a new camera layout until someone has labelled footage from that site and checked the findings.",
    },
    ...(ephemeral
      ? [
          {
            label: "L3",
            title: "This demo resets stored jobs on restart.",
            body: "The free server uses ephemeral storage. Job folders, annotated videos and review notes disappear when the service restarts or redeploys. Download the CSV for any record you need to keep.",
          },
        ]
      : []),
    ...(!fullLength
      ? [
          {
            label: "L4",
            title: `Only the first ${cap} seconds are read.`,
            body: `This server caps analysis at ${cap} seconds. Longer clips are trimmed by frame count before inference.`,
          },
        ]
      : []),
    {
      label: "L5",
      title: "This server is CPU-only.",
      body: `The deployed demo runs ${backend} on CPU: ${liveNote}. Live 15+ FPS needs a GPU or edge accelerator.`,
    },
  ];

  return (
    <section className="section limits" id="limits" aria-labelledby="limits-title">
      <div className="page">
        <div className="limits__head">
          <p className="kicker">04 / Operating limits</p>
          <h2 id="limits-title">Known limits</h2>
          <p>
            These are the failure cases we would tell the client on day one. They are part of the
            product, not fine print.
          </p>
        </div>
        <dl className="limits__grid">
          {limits.map((limit) => (
            <div className="limit" key={limit.label}>
              <dt>
                <span className="mono">{limit.label}</span>
                <strong>{limit.title}</strong>
              </dt>
              <dd>{limit.body}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}
