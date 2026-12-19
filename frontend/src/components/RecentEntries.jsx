import { ArrowUpRight } from "lucide-react";
import { fmtDate, statusLabel } from "../lib/format";

export default function RecentEntries({ jobs, onOpen }) {
  return (
    <section className="section recent" id="recent" aria-labelledby="recent-title">
      <div className="page recent__grid">
        <div className="recent__intro">
          <p className="kicker">02 / Register</p>
          <h2 id="recent-title">Recent analyses</h2>
          <p>
            Every clip read on this server gets a job folder with an annotated video, a timestamped
            finding log and an exportable CSV. Select a row to reopen its evidence.
          </p>
          {jobs.length === 0 && (
            <p className="recent__empty-note">
              <strong>No entries on this server yet.</strong> The free demo uses ephemeral storage, so
              job files and review notes reset when the service restarts. Run a clip to create the first
              entry.
            </p>
          )}
        </div>

        <div className="recent__list">
          {jobs.length > 0 ? (
            <ul className="entry-list">
              {jobs.map((job) => (
                <li key={job.id}>
                  <button type="button" className="entry-row" onClick={() => onOpen(job.id)}>
                    <span className="entry-row__main">
                      <strong>{job.filename}</strong>
                      <span className="mono">{job.id}</span>
                    </span>
                    <span className="entry-row__meta">
                      <span className="mono">{fmtDate(job.created_at)}</span>
                      <span className={`tag tag--${job.status}`}>{statusLabel(job.status)}</span>
                      <span className="entry-row__alerts mono">
                        {job.alerts} flag{job.alerts === 1 ? "" : "s"}
                      </span>
                    </span>
                    <ArrowUpRight size={16} aria-hidden="true" />
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <div className="recent__empty">
              <span className="mono">NO ENTRIES FILED</span>
              <span>Upload a clip above to populate the register.</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
