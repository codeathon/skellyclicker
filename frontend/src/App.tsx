import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, AppSession, client, type VersionInfo } from "./api/client";
import { humanLabelsDisplayName, labelsFileBasename } from "./api/labelsCsvName";
import { pathDialog } from "./api/pathDialog";
import { DlcSettings } from "./components/DlcSettings";
import { JobProgressBar, JobProgressState } from "./components/JobProgressBar";
import { LabelingCanvas } from "./components/LabelingCanvas";
import { LoadedAssets } from "./components/LoadedAssets";
import { NextStepBanner } from "./components/NextStepBanner";
import { WorkflowStepper } from "./components/WorkflowStepper";
import {
  canAnalyze,
  canOpenLabeler,
  canTrain,
  isSafeProjectName,
  safeProjectName,
  analyzeBlockReason,
  deriveWorkflowGuide,
  trainBlockReason,
  StepId,
} from "./workflow/workflowSteps";

/** Soft banner duration for "job still running" conflicts. */
const WARNING_FLASH_MS = 3500;

/** Set true to show Import Human/Machine Labels under Resume / import. */
const SHOW_LABEL_IMPORT_CONTROLS = false;

function promptText(label: string, defaultValue = ""): string | null {
  const v = window.prompt(label, defaultValue);
  return v?.trim() || null;
}

function parseBodyparts(raw: string): string[] {
  return raw
    .split(/[,;\n]+/)
    .map((p) => p.trim())
    .filter(Boolean);
}

/** Shown in header — saved session filename or unsaved placeholder. */
function sessionLabel(session: AppSession): string {
  if (session.session_saved_path) {
    const parts = session.session_saved_path.split(/[/\\]/);
    return parts[parts.length - 1] || session.session_saved_path;
  }
  return "Unsaved session";
}

function LabelerHeaderLabels({ session }: { session: AppSession }) {
  const human = humanLabelsDisplayName(session.human_labels_path, session.videos);
  const machine = labelsFileBasename(session.machine_labels_path);
  return (
    <div className="labeler-header-labels">
      <span className="session-label labeler-header-row">Human: {human}</span>
      {machine ? (
        <span className="session-label labeler-header-row">
          Model overlay (read-only): {machine}
        </span>
      ) : (
        <span className="session-label labeler-header-row labeler-header-row--muted">
          No machine overlay loaded
        </span>
      )}
    </div>
  );
}

function headerLabel(session: AppSession, labeling: boolean): string | null {
  if (labeling) {
    return null;
  }
  return sessionLabel(session);
}

export default function App() {
  const [session, setSession] = useState<AppSession | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [warning, setWarning] = useState<string | null>(null);
  const [versionProblem, setVersionProblem] = useState<string | null>(null);
  const [openingLabeler, setOpeningLabeler] = useState(false);
  const [jobProgress, setJobProgress] = useState<JobProgressState | null>(null);
  // Last failed job's reason, shown next to the Train / Analyze buttons.
  const [jobFailure, setJobFailure] = useState<string | null>(null);
  const watchedJobRef = useRef<string | null>(null);
  const hideJobTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const warningTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const flashWarning = useCallback((message: string) => {
    setWarning(message);
    if (warningTimerRef.current) clearTimeout(warningTimerRef.current);
    warningTimerRef.current = setTimeout(() => {
      setWarning(null);
      warningTimerRef.current = null;
    }, WARNING_FLASH_MS);
  }, []);

  useEffect(() => {
    return () => {
      if (warningTimerRef.current) clearTimeout(warningTimerRef.current);
    };
  }, []);

  const refresh = useCallback(async () => {
    setSession(await client.getSession());
  }, []);

  const clearJobProgressLater = useCallback((delayMs = 2500) => {
    if (hideJobTimerRef.current) clearTimeout(hideJobTimerRef.current);
    hideJobTimerRef.current = setTimeout(() => {
      setJobProgress(null);
      watchedJobRef.current = null;
    }, delayMs);
  }, []);

  const watchJob = useCallback(
    (jobId: string, jobName: string) => {
      if (watchedJobRef.current === jobId) return;
      watchedJobRef.current = jobId;

      const ws = new WebSocket(
        `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/jobs/${jobId}`,
      );

      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "progress") {
          setJobProgress({
            jobId,
            jobName,
            percent: msg.percent ?? null,
            message: msg.message ?? "",
            status: "running",
          });
        }
        if (msg.type === "done") {
          const failed = msg.status === "failed";
          if (failed) {
            // The progress card fades; the reason must stay on screen.
            const reason = msg.message || `${jobName} failed`;
            setError(reason);
            setJobFailure(reason);
          }
          setJobProgress({
            jobId,
            jobName,
            percent: failed ? msg.percent ?? null : 1,
            message: msg.message ?? (failed ? "Job failed" : "Complete"),
            status: failed ? "failed" : "completed",
          });
          refresh().then(() => clearJobProgressLater(failed ? 5000 : 2500));
          ws.close();
        }
      };

      ws.onerror = () => {
        setJobProgress((prev) =>
          prev
            ? { ...prev, message: "Lost connection to job stream", status: "failed" }
            : prev,
        );
      };
    },
    [refresh, clearJobProgressLater],
  );

  const startJob = useCallback(
    async (jobId: string, jobName: string) => {
      if (hideJobTimerRef.current) clearTimeout(hideJobTimerRef.current);
      setJobFailure(null);
      setJobProgress({
        jobId,
        jobName,
        percent: null,
        message: "Starting…",
        status: "running",
      });
      watchJob(jobId, jobName);
      try {
        const job = await client.getJob(jobId);
        if (job.status === "failed") {
          const reason = job.message || `${job.name} failed`;
          setError(reason);
          setJobFailure(reason);
        }
        setJobProgress({
          jobId,
          jobName: job.name,
          percent: job.progress_percent,
          message: job.message || "Running…",
          status:
            job.status === "failed"
              ? "failed"
              : job.status === "completed"
                ? "completed"
                : "running",
        });
      } catch {
        /* WS will drive updates */
      }
      await refresh();
    },
    [watchJob, refresh],
  );

  // Say so when this page, the build on disk, and the server disagree, so a
  // stale page never silently hides new features.
  useEffect(() => {
    client
      .getVersion()
      .then((v) => setVersionProblem(describeVersionProblem(__APP_VERSION__, v)))
      .catch(() => undefined);
  }, []);

  // Fresh in-memory session every time the app is opened (no Start New button).
  useEffect(() => {
    client
      .newSession()
      .then(setSession)
      .catch((e) => setError(String(e)));
  }, []);

  // Reattach to a running job after page reload.
  useEffect(() => {
    if (!session?.active_job_id) return;
    const name =
      session.workflow_state === "training" ? "Train Network" : "Analysis";
    startJob(session.active_job_id, name).catch((e) => setError(String(e)));
  }, [session?.active_job_id, session?.workflow_state, startJob]);

  const labeling = session?.workflow_state === "labeling";

  useEffect(() => {
    document.body.classList.toggle("labeling-mode", !!labeling);
    return () => document.body.classList.remove("labeling-mode");
  }, [labeling]);

  const reportFailure = useCallback(
    (e: unknown) => {
      if (e instanceof ApiError && e.status === 409) {
        flashWarning(e.message);
        return;
      }
      setError(e instanceof Error ? e.message : String(e));
    },
    [flashWarning],
  );

  const run = async (fn: () => Promise<AppSession>) => {
    try {
      setError(null);
      setSession(await fn());
    } catch (e) {
      reportFailure(e);
    }
  };

  if (!session) return <div className="app">Loading…</div>;

  const guide = deriveWorkflowGuide(session);
  const focusStep = guide.currentStepId;

  const stepGroupClass = (steps: StepId[]) =>
    steps.includes(focusStep as StepId) ? "action-group highlight" : "action-group";

  return (
    <div className={labeling ? "app app--labeling" : "app"}>
      <header>
        <div className="header-left">
          {labeling ? (
            <LabelerHeaderLabels session={session} />
          ) : (
            <span className="session-label">{headerLabel(session, labeling)}</span>
          )}
          <p className="status">{session.status_message}</p>
        </div>
        <h1>
          SkellyClicker <span className="app-version">{__APP_VERSION__}</span>
        </h1>
      </header>
      {versionProblem && (
        <div className="version-problem" role="alert">
          {versionProblem}
        </div>
      )}

      <div className={labeling ? "layout layout--labeling" : "layout"}>
        {!labeling && (
          <aside>
            <LoadedAssets session={session} />
          </aside>
        )}

        <main className={labeling ? "main--labeling" : undefined}>
          {error && <div className="error">{error}</div>}
          {warning && (
            <div className="warning" role="status">
              {warning}
            </div>
          )}
          {jobProgress && <JobProgressBar progress={jobProgress} />}
          {!labeling && (
            <>
              <WorkflowStepper guide={guide} />
              <NextStepBanner nextStep={guide.nextStep} />
              {session.project_name_issue && (
                <div className="error project-name-issue" role="alert">
                  <span>{session.project_name_issue}</span>
                  {session.project_name_suggestion && (
                    <button
                      type="button"
                      disabled={!!session.active_job_id}
                      onClick={() => run(() => client.fixProjectName())}
                    >
                      Rename to {session.project_name_suggestion}
                    </button>
                  )}
                </div>
              )}
            </>
          )}

          {labeling ? (
            <LabelingCanvas
              humanLabelsPath={session.human_labels_path}
              machineLabelsPath={session.machine_labels_path}
              videoPaths={session.videos}
              onClose={(updated) => setSession(updated)}
              onSessionUpdate={(updated) => setSession(updated)}
            />
          ) : (
            <section className="panel actions">
              <div className={stepGroupClass(["videos"])}>
                <h3>Videos</h3>
                {session.videos?.length ? (
                  <>
                    <p className="hint inline-hint">
                      {session.labeling_mode === "synced"
                        ? `${session.videos.length} cameras · shared timeline (grid)`
                        : session.labeling_mode === "corpus"
                          ? `${session.videos.length} videos · label one at a time`
                          : "1 video"}
                    </p>
                  <ul className="video-list">
                    {session.videos.map((p) => {
                      const name = p.split(/[/\\]/).pop() ?? p;
                      return (
                        <li key={p} className="video-list-item">
                          <span className="video-list-name" title={p}>
                            {name}
                          </span>
                          <button
                            type="button"
                            className="video-remove-btn"
                            aria-label={`Remove ${name}`}
                            disabled={!!session.active_job_id}
                            onClick={() => run(() => client.removeVideo(p))}
                          />
                        </li>
                      );
                    })}
                  </ul>
                  </>
                ) : (
                  <p className="hint inline-hint">
                    Add synchronized cameras (same length → grid) or separate
                    experiment videos (different lengths → one at a time).
                  </p>
                )}
                <button
                  disabled={!!session.active_job_id}
                  onClick={async () => {
                    const paths = await pathDialog.openVideos("Add videos");
                    if (paths) run(() => client.addVideos(paths));
                  }}
                >
                  Add Videos
                </button>
              </div>

              <div className={stepGroupClass(["dlc"])}>
                <h3>DeepLabCut</h3>
                <button
                  onClick={async () => {
                    const parent = await pathDialog.openDirectory(
                      "Parent directory for new DLC project",
                    );
                    if (!parent) return;
                    let name = promptText(
                      "Project name (letters, numbers, _ and - only)",
                    );
                    // A dot in the name makes DeepLabCut training fail later.
                    while (name && !isSafeProjectName(name)) {
                      name = promptText(
                        `"${name}" can't be used: no dots, spaces or other symbols.\n` +
                          "Use this name or edit it:",
                        safeProjectName(name),
                      );
                    }
                    if (!name) return;
                    let bodyparts = session.tracked_point_names;
                    if (!bodyparts.length) {
                      const raw = promptText(
                        "Bodyparts (comma-separated, e.g. nose,left_eye,right_eye)",
                      );
                      if (!raw) return;
                      bodyparts = parseBodyparts(raw);
                      if (!bodyparts.length) return;
                    }
                    run(() => client.createDlc(parent, name, bodyparts));
                  }}
                >
                  Create DLC Project
                </button>
                <button
                  onClick={async () => {
                    const p = await pathDialog.openDlcProject(
                      "DLC project folder",
                    );
                    if (p) run(() => client.loadDlc(p));
                  }}
                >
                  Load DLC Project
                </button>
              </div>

              <div className={stepGroupClass(["label", "review"])}>
                <h3>Labels</h3>
                <p className="hint inline-hint">
                  Open labeler to create or edit frames using bodyparts from your
                  DLC project. After analyze, press m in the labeler to overlay
                  machine predictions.
                </p>
                <button
                  disabled={!canOpenLabeler(session) || openingLabeler}
                  onClick={async () => {
                    setOpeningLabeler(true);
                    try {
                      await run(client.openLabeler);
                    } finally {
                      setOpeningLabeler(false);
                    }
                  }}
                >
                  {openingLabeler ? "Opening labeler…" : "Open Labeler"}
                </button>
                {!canOpenLabeler(session) && (
                  <p className="hint inline-hint">
                    Add videos plus labels or a DLC project with bodyparts.
                  </p>
                )}
              </div>

              {SHOW_LABEL_IMPORT_CONTROLS && (
              <details
                className="resume-section"
                open={guide.showResumeSection}
              >
                <summary>Resume / import</summary>
                <div className="resume-section-body">
                      <button
                        onClick={async () => {
                          const p = await pathDialog.openCsv("Human labels CSV");
                          if (p) run(() => client.setHumanLabels(p));
                        }}
                      >
                        Import Human Labels
                      </button>
                      <button
                        onClick={async () => {
                          const p = await pathDialog.openCsv("Machine labels CSV");
                          if (p) run(() => client.setMachineLabels(p));
                        }}
                        title="Load model predictions for overlay in the labeler (read-only; press m)"
                      >
                        Import Machine Labels
                      </button>
                      <p className="hint inline-hint">
                        Machine labels are model output for review only — not editable in
                        the labeler.
                      </p>
                </div>
              </details>
              )}

              <div className={stepGroupClass(["train", "analyze"])}>
                <h3>Train &amp; Analyze</h3>
                <p className="hint">
                  Train Network uses your saved human labels only. Scrub the labeler
                  for live model preview after training; use Full Analysis to write
                  machine-label CSVs for every frame.
                </p>
                <DlcSettings session={session} onUpdate={run} />
                <button
                  disabled={!canTrain(session)}
                  title={trainBlockReason(session) ?? undefined}
                  onClick={async () => {
                    try {
                      const { job_id } = await client.train();
                      await startJob(job_id, "Train Network");
                    } catch (e) {
                      reportFailure(e);
                    }
                  }}
                >
                  Train Network
                </button>
                {!canTrain(session) && trainBlockReason(session) && (
                  <p className="hint inline-hint">{trainBlockReason(session)}</p>
                )}
                <button
                  disabled={!canAnalyze(session)}
                  title={analyzeBlockReason(session) ?? undefined}
                  onClick={async () => {
                    const paths = session.videos ?? [];
                    try {
                      const { job_id } = await client.analyze(paths, true);
                      await startJob(job_id, "Full Analysis");
                    } catch (e) {
                      reportFailure(e);
                    }
                  }}
                >
                  Full Analysis
                </button>
                {!canAnalyze(session) && analyzeBlockReason(session) && (
                  <p className="hint inline-hint">{analyzeBlockReason(session)}</p>
                )}
                {jobFailure && (
                  <div className="error job-failure" role="alert">
                    {jobFailure}
                  </div>
                )}
              </div>

              <div className="session-actions">
                <button
                  onClick={() => run(client.newSession)}
                  title="Clear videos, labels, and DLC paths from this session"
                >
                  New Session
                </button>
                <button
                  onClick={async () => {
                    const defaultName = session.session_saved_path
                      ? session.session_saved_path.split(/[/\\]/).pop() ??
                        "session.json"
                      : "session.json";
                    const p = await pathDialog.saveSessionJson(defaultName);
                    if (p) run(() => client.saveSession(p));
                  }}
                >
                  Save Session
                </button>
                <button
                  onClick={async () => {
                    const p = await pathDialog.openSessionJson();
                    if (p) run(() => client.loadSession(p));
                  }}
                >
                  Load Session
                </button>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}

function describeVersionProblem(page: string, v: VersionInfo): string | null {
  const dist = v.frontend_dist.replace(/[\\/]dist$/, "");
  if (!v.frontend_build) {
    return `The server (${v.server}) has no page build. Run: cd ${dist} && npm install && npm run build, then reload.`;
  }
  if (page !== v.frontend_build) {
    return `This tab shows an old page (${page}); the server has ${v.frontend_build}. Reload with Ctrl+Shift+R (Cmd+Shift+R on Mac).`;
  }
  if (v.frontend_build !== v.server) {
    return `Page build ${v.frontend_build} does not match the server code ${v.server}. Run: cd ${dist} && npm run build, restart the server, then reload.`;
  }
  return null;
}
