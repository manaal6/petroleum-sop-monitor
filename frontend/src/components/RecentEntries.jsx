import AnimatedList from "../reactbits/AnimatedList";
import { fmtDate, statusLabel } from "../lib/format";

export default function RecentEntries({ jobs, onOpen }) {
  return (
    <section className="section recent" id="recent" aria-labelledby="recent-title">
      <div className="page recent__grid">
        <div className="recent__intro">
          <p className="kicker">02 / Register</p>
          <h2 id="recent-title">Recent entries</h2>
          <p>
            Every clip read on this server gets a folder, an annotated video and a violation log. Open an entry to
            inspect its findings.
          </p>
          {jobs.length === 0 && <p className="recent__empty-note">The register is empty. Write the first entry above.</p>}
        </div>

        <div className="recent__list">
          {jobs.length > 0 ? (
            <AnimatedList
              items={jobs.map((job) => ({ ...job, title: job.filename, description: job.id }))}
              renderItem={(item) => (
                <div className="entry-row">
                  <div className="entry-row__main">
                    <strong>{item.filename}</strong>
                    <span className="mono">{item.id}</span>
                  </div>
                  <div className="entry-row__meta">
                    <span className="mono">{fmtDate(item.created_at)}</span>
                    <span className={`tag tag--${item.status}`}>{statusLabel(item.status)}</span>
                    <span className="entry-row__alerts mono">
                      {item.alerts} flag{item.alerts === 1 ? "" : "s"}
                    </span>
                  </div>
                </div>
              )}
              onItemSelect={(item) => onOpen(item.id)}
              initialSelectedIndex={-1}
              selectOnHover
              enableArrowNavigation
              animation="fade"
              stagger={0.07}
              showGradients={false}
              displayScrollbar={false}
              frame={false}
              theme="light"
              radius={0}
              gap={0}
              width="100%"
              maxHeight={420}
              accentColor="#171A16"
              className="recent-list"
              itemClassName="recent-list__item"
            />
          ) : (
            <div className="recent__empty" aria-hidden="true">
              <span className="mono">No entries filed</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
