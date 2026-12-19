import { useCallback, useEffect, useRef, useState } from "react";
import Masthead from "./components/Masthead";
import UploadHero from "./components/UploadHero";
import Report from "./components/Report";
import RecentEntries from "./components/RecentEntries";
import { DemoNote, HowItReads } from "./components/InfoSections";

const reduced = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export default function App() {
  const [info, setInfo] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [job, setJob] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [fatal, setFatal] = useState("");
  const pollRef = useRef(null);

  const stopPoll = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const loadJobs = useCallback(async () => {
    try {
      const res = await fetch("/api/jobs?limit=8");
      if (res.ok) setJobs(await res.json());
    } catch {
      /* the banner is driven by the info request */
    }
  }, []);

  const fetchAlerts = useCallback(async (id) => {
    try {
      const res = await fetch(`/api/jobs/${id}/alerts`);
      if (res.ok) setAlerts(await res.json());
    } catch {
      /* leave the last known log in place */
    }
  }, []);

  const beginPoll = useCallback(
    (id) => {
      stopPoll();
      const tick = async () => {
        try {
          const res = await fetch(`/api/jobs/${id}`);
          if (!res.ok) return;
          const next = await res.json();
          setJob((prev) => (prev && prev.id === id ? next : prev));
          if (next.status === "done" || next.status === "error") {
            stopPoll();
            await fetchAlerts(id);
            await loadJobs();
          } else if (next.status === "processing") {
            await fetchAlerts(id);
          }
        } catch {
          /* transient network error, the next tick retries */
        }
      };
      tick();
      pollRef.current = setInterval(tick, 1200);
    },
    [fetchAlerts, loadJobs, stopPoll]
  );

  useEffect(() => {
    loadJobs();
    fetch("/api/info")
      .then((res) => {
        if (!res.ok) throw new Error("offline");
        return res.json();
      })
      .then(setInfo)
      .catch(() => setFatal("The analysis API is not reachable. Start the server and reload."));
    return stopPoll;
  }, [loadJobs, stopPoll]);

  const scrollTo = useCallback((id) => {
    window.setTimeout(() => {
      document.getElementById(id)?.scrollIntoView({
        behavior: reduced() ? "auto" : "smooth",
        block: "start",
      });
    }, 60);
  }, []);

  const openJob = useCallback(
    async (id) => {
      setFatal("");
      try {
        const res = await fetch(`/api/jobs/${id}`);
        if (!res.ok) throw new Error("missing");
        const next = await res.json();
        setJob(next);
        if (next.status === "done" || next.status === "error") {
          await fetchAlerts(id);
          stopPoll();
        } else if (next.status === "processing" || next.status === "queued") {
          await fetchAlerts(id);
          beginPoll(id);
        }
        scrollTo("entry");
      } catch {
        setFatal("That entry could not be opened. It may have been removed from the server.");
      }
    },
    [beginPoll, fetchAlerts, scrollTo, stopPoll]
  );

  const upload = useCallback(
    async (files, options = {}) => {
      setFatal("");
      const list = (Array.isArray(files) ? files : files ? [files] : []).filter(Boolean);
      if (!list.length) return "No clips were selected.";
      const created = [];
      let firstError = "";
      const drawnZones = options.zones && Object.keys(options.zones).length > 0 ? options.zones : null;
      for (const file of list) {
        try {
          const body = new FormData();
          body.append("file", file);
          if (drawnZones) body.append("zones", JSON.stringify(drawnZones));
          const res = await fetch("/api/jobs", { method: "POST", body });
          const payload = await res.json().catch(() => ({}));
          if (!res.ok) {
            firstError = payload.detail || `${file.name} could not be uploaded.`;
            continue;
          }
          created.push(payload);
        } catch {
          return "Could not reach the analysis server. Check that it is running and try again.";
        }
      }
      if (!created.length) return firstError || "No clips were uploaded.";
      const first = created[0];
      setJob(first.job);
      setAlerts([]);
      beginPoll(first.id);
      loadJobs();
      scrollTo("entry");
      return "";
    },
    [beginPoll, loadJobs, scrollTo]
  );

  const uploadStream = useCallback(
    async (url, options = {}) => {
      setFatal("");
      try {
        const body = new FormData();
        body.append("url", url);
        if (options.seconds) body.append("seconds", String(options.seconds));
        const drawnZones = options.zones && Object.keys(options.zones).length > 0 ? options.zones : null;
        if (drawnZones) body.append("zones", JSON.stringify(drawnZones));
        const res = await fetch("/api/jobs/stream", { method: "POST", body });
        const payload = await res.json().catch(() => ({}));
        if (!res.ok) return payload.detail || "The stream could not be opened.";
        setJob(payload.job);
        setAlerts([]);
        beginPoll(payload.id);
        loadJobs();
        scrollTo("entry");
        return "";
      } catch {
        return "Could not reach the analysis server. Check that it is running and try again.";
      }
    },
    [beginPoll, loadJobs, scrollTo]
  );

  const newEntry = useCallback(() => {
    stopPoll();
    setJob(null);
    setAlerts([]);
    scrollTo("new-entry");
  }, [scrollTo, stopPoll]);

  const refreshAlerts = useCallback(async () => {
    if (job?.id) await fetchAlerts(job.id);
  }, [fetchAlerts, job?.id]);

  return (
    <div id="top">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Masthead info={info} hasEntry={Boolean(job)} onNewEntry={newEntry} />

      {fatal && (
        <div className="server-error" role="alert">
          <div className="page">{fatal}</div>
        </div>
      )}

      <main id="main">
        {job ? (
          <Report
            key={job.id}
            job={job}
            alerts={alerts}
            onRefreshAlerts={refreshAlerts}
            onJobsChanged={loadJobs}
            onNewEntry={newEntry}
          />
        ) : (
          <UploadHero info={info} onUpload={upload} onUploadStream={uploadStream} />
        )}

        <RecentEntries jobs={jobs} onOpen={openJob} />
        <HowItReads info={info} />
        <DemoNote />
      </main>

      <footer className="footer">
        <div className="page footer__inner">
          <div className="footer__brand">
            <span className="brand__mark brand__mark--small" aria-hidden="true">
              G
            </span>
            <p>
              <strong>Petroleum Station SOP Monitor</strong>
              <span>SOP Duty Log · demo build</span>
            </p>
          </div>
          <p className="footer__note">
            Video stays on the analysis server in its entry folder and resets on restart or redeploy.
          </p>
          <p className="footer__credits">
            React + FastAPI · YOLO11m · motion components adapted from{" "}
            <a href="https://reactbits.dev" rel="noreferrer">
              ReactBits
            </a>{" "}
            · type under SIL OFL
          </p>
        </div>
      </footer>
    </div>
  );
}
