export const fmtBytes = (n) => {
  if (!n) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const i = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  return `${(n / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
};

export const fmtClock = (seconds) => {
  const s = Math.max(0, Number(seconds) || 0);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${(s % 60).toFixed(1).padStart(4, "0")}`;
};

export const fmtDate = (iso) => {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
};

export const stateLabel = (key) =>
  ({
    clamp_connected: "Grounding clamp connected",
    clamp_disconnected_visible: "Clamp visibly disconnected",
    clamp_visible: "Clamp visible in frame",
    extinguisher_deployed: "Extinguisher deployed",
    hose_connected: "Discharge hose connected",
    personnel_present: "Personnel present",
    safety_protection_skipped: "Safety protection skipped",
    tanker_moving: "Tanker moving",
    unloading_active: "Unloading active",
  })[key] || key.replaceAll("_", " ");

export const statusLabel = (status) =>
  ({ queued: "Queued", processing: "Reading", done: "Filed", error: "Failed" })[status] || status;

export const severityLabel = (severity) =>
  ({ warning: "Warning", critical: "Critical", info: "Note" })[severity] || severity;

export const reviewLabel = (status) =>
  ({ pending: "Pending review", confirmed: "Confirmed", dismissed: "Dismissed" })[status] || status;

export const stampFor = (alerts, status) => {
  if (status === "error") return { label: "Failed", tone: "failed", note: "No entry filed" };
  if (status !== "done") return { label: "Reading clip", tone: "reading", note: "CPU inference" };
  if (alerts.length === 0) return { label: "Clear", tone: "clear", note: "0 rule flags" };
  const pending = alerts.filter((a) => a.review_status === "pending").length;
  const confirmed = alerts.filter((a) => a.review_status === "confirmed").length;
  if (pending > 0) {
    return {
      label: "Pending review",
      tone: "pending",
      note: `${alerts.length} rule flag${alerts.length === 1 ? "" : "s"}`,
    };
  }
  if (confirmed > 0) {
    return {
      label: "Violation confirmed",
      tone: "confirmed",
      note: `${confirmed} of ${alerts.length} confirmed`,
    };
  }
  return {
    label: "Dismissed",
    tone: "dismissed",
    note: `${alerts.length} rule flag${alerts.length === 1 ? "" : "s"} dismissed`,
  };
};
