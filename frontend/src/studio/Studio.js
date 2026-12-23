import React, { useEffect, useRef, useState } from "react";
import {
  BrowserRouter,
  Routes,
  Route,
  NavLink,
  Link,
  useNavigate,
  useParams,
  useLocation,
} from "react-router-dom";
import {
  Plus,
  History,
  Mic2,
  AudioLines,
  Settings2,
  Cloud,
  Trash2,
  ChevronRight,
  UploadCloud,
  LockKeyhole,
  FileAudio,
  UserRound,
  Check,
  ShieldCheck,
} from "lucide-react";
import {
  apiFetch,
  getCurrentUser,
  getAuthConfig,
  guestLogin,
  uploadVideo,
  getAnalysisById,
  getAnalyses,
  logout,
} from "../services/api";
import { setGeminiKey, getGeminiKey } from "../services/geminiKey";
import { normalize, demo, paced, count, format, flagged, MODEL } from "./review";
import { list, save, remove, load } from "./storage";
import { run, prefetch } from "./inference";
import Review from "./Workspace";
import Coach, { Recorder } from "./Coach";
import { PracticeHistory, Conversation } from "./Conversations";
import { Tutorial, Finished, Notice, OwnCheck, ShareChoice, planCheck } from "./Listen";
import { join, event, session, enrolled, leave, logTalk } from "./study";
import { choice, agreed, decide, removeAll } from "./sharing";
import Privacy from "./Privacy";
import "@fontsource-variable/inter/index.css";
import "@fontsource-variable/manrope/index.css";
import "./studio.css";

const del = (path) =>
  apiFetch(path, {
    method: "DELETE",
    headers: { "X-Speechably-Action": "delete" },
  });
const rate = (a) =>
  a.rows
    ? Math.round(
        (a.rows.reduce((s, r) => s + count(r.text), 0) * 60) / a.duration,
      )
    : Math.round(a.avg_wps * 60);
function Studio() {
  const [config, configure] = useState({}),
    [user, setUser] = useState(null);
  const loc = useLocation();
  useEffect(() => {
    getAuthConfig().then((c) => {
      configure({ study: null, sharing: false, ...c });
      if (c?.mode) getCurrentUser().then(setUser);
    });
  }, []);
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [loc.pathname]);
  const props = { user, config, setUser };
  return (
    <>
      <header>
        <div className="bar">
          <Link className="brand" to="/">
            <img src="/mark.svg" alt="" />
            Speechably
          </Link>
          <nav>
            {[
              ["/", "Review", AudioLines],
              ["/history", "Library", History],
              ["/practice", "Practice", Mic2],
            ].map(([url, title, Icon]) => (
              <NavLink
                key={url}
                to={url}
                className={({ isActive }) =>
                  isActive ||
                  (url === "/" && /^\/(analysis|sample)/.test(loc.pathname))
                    ? "active"
                    : ""
                }
              >
                <Icon />
                {title}
              </NavLink>
            ))}
          </nav>
          <div className="actions">
            <Link to="/new" className="btn main">
              <Plus />
              New recording
            </Link>
            <Link
              className="avatar"
              title="Account and settings"
              aria-label="Account and settings"
              to="/settings"
            >
              {user?.name?.[0] || <UserRound />}
            </Link>
          </div>
        </div>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Home {...props} />} />
          <Route path="/sample" element={<Sample {...props} />} />
          <Route path="/privacy" element={<Privacy {...props} />} />
          <Route path="/new" element={<New {...props} />} />
          <Route path="/analysis/:id" element={<Saved {...props} />} />
          <Route path="/history" element={<Library {...props} />} />
          <Route path="/practice" element={<Practice />} />
          <Route path="/practice-analysis/:id" element={<Conversation />} />
          <Route path="/dashboard" element={<Library {...props} />} />
          <Route path="/analysis" element={<Library {...props} />} />
          <Route path="/login" element={<Settings {...props} />} />
          <Route path="/settings" element={<Settings {...props} />} />
          <Route
            path="*"
            element={
              <p>
                Page unavailable. <Link to="/sample">Open the sample</Link>
              </p>
            }
          />
        </Routes>
      </main>
      <footer>
        <Link to="/privacy">Privacy</Link>
      </footer>
    </>
  );
}
export default function App() {
  return (
    <BrowserRouter>
      <Studio />
    </BrowserRouter>
  );
}
// Held in memory, so the player can open at the flagged line even where the host does not serve ranges.
function Sample(props) {
  const [url, set] = useState();
  useEffect(() => {
    let active = true,
      made;
    fetch("/sample.mp3")
      .then((r) => (r.ok ? r.blob() : Promise.reject()))
      .then((b) => {
        if (active) set((made = URL.createObjectURL(b)));
      })
      .catch(() => active && set("/sample.mp3"));
    return () => {
      active = false;
      if (made) URL.revokeObjectURL(made);
    };
  }, []);
  return url ? <Review key="demo" data={demo} url={url} {...props} /> : <p>Opening the sample…</p>;
}
// While a study runs, half of new visitors get the listening tutorial and half the sample review.
function Home(props) {
  const { config } = props;
  const [view, show] = useState(null);
  useEffect(() => {
    if (config.study === undefined) return; // settings still loading
    let active = true;
    join(config.study).then((s) => {
      if (active) show(s?.clips && !s.finished ? s : "sample");
    });
    return () => {
      active = false;
    };
  }, [config]);
  if (!view) return <p>Loading…</p>;
  if (view === "finished") return <Finished />;
  if (view === "sample")
    return (
      <>
        {config.study && <Notice />}
        <Sample {...props} />
      </>
    );
  return <Tutorial study={view} version={MODEL} onDone={(skipped) => show(skipped ? "sample" : "finished")} />;
}
function Saved(props) {
  const { id } = useParams(),
    [record, set] = useState(),
    [unshared, warn] = useState(""),
    [error, fail] = useState("");
  useEffect(() => {
    let active = true,
      url;
    async function open() {
      let data, blob;
      if (id.startsWith("cloud-"))
        data = await apiFetch("/reviews/" + id.slice(6));
      else if (/^\d+$/.test(id)) {
        data = normalize(await getAnalysisById(id));
        const [cached, media] = await load(id);
        if (cached?.date === data.date && cached.name === data.name)
          blob = media;
      } else [data, blob] = await load(id);
      if (!data) throw Error("This review is unavailable on this device.");
      if (!active) return;
      if (blob) url = URL.createObjectURL(blob);
      set({ data, url });
    }
    open().catch((e) => fail(e.message));
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [id]);
  // Lines are rated once, before any label is seen. If that is not possible for this review, the
  // results are shown and it is never asked for later.
  const { config } = props;
  const loaded = config.study !== undefined;
  const pending = record?.data.check;
  const wanted = pending && record.url && ((config.study && session()?.session) || (config.sharing && agreed()));
  useEffect(() => {
    // A plan that can no longer run (they left the study, say) ends here, since the labels now show.
    if (!loaded || !pending || (pending.cards && wanted)) return;
    const plan = wanted ? planCheck(record.data.rows, config.study) : { cards: [] };
    if (wanted && config.study) logTalk(plan.talk, record.data.rows, record.data.version || MODEL);
    keep(plan.cards.length ? plan : false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loaded, pending, wanted]);
  function keep(check) {
    const data = { ...record.data, check };
    save(id, data).catch(() => {});
    set({ ...record, data });
  }
  if (error)
    return (
      <p role="alert">
        {error} <Link to="/history">Library</Link>
      </p>
    );
  if (!record || (pending && (!loaded || !pending.cards))) return <p>Opening review…</p>;
  if (pending && wanted)
    return (
      <OwnCheck
        rows={record.data.rows}
        url={record.url}
        config={config}
        version={record.data.version || MODEL}
        plan={pending}
        onStep={keep}
        onDone={(failed) => {
          if (failed)
            warn(
              failed === 1
                ? "One line could not be shared. Nothing was saved for it."
                : failed + " lines could not be shared. Nothing was saved for them.",
            );
          keep(false);
        }}
      />
    );
  return (
    <>
      {unshared && (
        <p className="notice" role="status">
          {unshared}
        </p>
      )}
      <Review key={id} id={id} {...record} {...props} />
    </>
  );
}
function New({ config, user, setUser }) {
  const fromPractice = useLocation().state?.take;
  const nav = useNavigate(),
    [file, choose] = useState(fromPractice),
    [mode, select] = useState("local"),
    [busy, update] = useState(""),
    [error, fail] = useState(""),
    [ready, check] = useState(false),
    [shared, share] = useState(choice),
    [models, status] = useState();
  const [recording, record] = useState(false);
  const abort = useRef();
  useEffect(() => {
    Promise.all(
      ["text", "voice"].map((name) =>
        fetch("/models/" + name + ".json").then((r) => r.json()),
      ),
    )
      .then((data) => check(data.every((m) => m?.parts?.length)))
      .catch(() => check(false));
    if (config.mode && !config.edge)
      apiFetch("/models")
        .then(status)
        .catch(() => {});
  }, [config]);
  useEffect(() => () => abort.current?.abort(), []);
  // Start downloading the models while the user picks or records a file.
  useEffect(() => {
    if (ready && mode === "local")
      prefetch({ offline: !!config.offline });
  }, [ready, mode, config.offline]);
  useEffect(() => {
    if (!busy) return;
    const warn = (e) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [busy]);
  const start = async () => {
    if (abort.current || !file) return;
    const controller = new AbortController();
    abort.current = controller;
    event("analysis_started");
    update("Preparing recording");
    fail("");
    try {
      if (
        !/\.(wav|mp3|mp4|m4a|ogg|mov|webm|mkv|avi)$/i.test(file.name) ||
        !file.size ||
        file.size > 200 * 1024 ** 2
      )
        throw Error("Choose a supported, nonempty file up to 200 MB.");
      let review,
        media = file,
        key = crypto.randomUUID();
      if (mode === "local") {
        const result = await run(file, update, null, controller.signal, {
          offline: !!config.offline,
        });
        review = {
          ...normalize({
            filename: file.name,
            duration: result.duration,
            engine:
              "Browser · " +
              result.device,
            transcription_data: result.rows,
            version: result.version,
          }),
          check: result.rows.some((r) => r.outcome),
          warnings: result.warnings || [],
          elapsedMs: result.elapsedMs,
        };
        if (result.playback) media = result.playback;
      } else {
        if (!user) {
          await guestLogin();
          setUser(await getCurrentUser());
        }
        const form = new FormData();
        form.append("file", file);
        const a = await uploadVideo(form, (p) =>
          update(p.message || "Processing recording"),
        );
        key = String(a.analysis_id);
        review = normalize(await getAnalysisById(key));
      }
      if (controller.signal.aborted) return;
      await save(key, review, media);
      event("analysis_done");
      nav("/analysis/" + key);
    } catch (e) {
      fail(
        e.name === "QuotaExceededError"
          ? "Device storage full. Free some space and try again."
          : e.message,
      );
    } finally {
      update("");
      abort.current = null;
    }
  };
  return (
    <section className="narrow">
      <h1>New recording</h1>
      <p>Upload a talk or record a short rehearsal in English.</p>
      {config.sharing && !shared && <ShareChoice onDecide={share} />}
      <article>
        <fieldset disabled={!!busy}>
          <label
            className="drop"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (!busy) choose(e.dataTransfer.files[0]);
            }}
          >
            <UploadCloud />
            <strong>{file?.name || "Choose a file or drop it here"}</strong>
            <small>WAV, MP3, M4A, OGG, WebM or video · 200 MB / 15 min</small>
            <input
              aria-label="Recording"
              type="file"
              accept="audio/*,video/*"
              onChange={(e) => choose(e.target.files[0])}
            />
          </label>
          <Recorder onFile={choose} onBusy={record} />
          <h3>Analysis location</h3>
          <select
            aria-label="Analysis location"
            value={mode}
            onChange={(e) => select(e.target.value)}
          >
            <option value="local">This device · experimental</option>
            {config.mode && !config.edge && (
              <option value="server">Python server</option>
            )}
          </select>
          {mode === "local" ? (
            <p>
              <LockKeyhole />{" "}
              {config.sharing && agreed()
                ? "Only lines you rate are shared. The rest of your audio stays on this device."
                : "Audio stays on this device."}{" "}
              {config.offline
                ? "Whisper is installed locally."
                : "First use downloads Whisper from Hugging Face."}{" "}
              {ready
                ? "Full comparison available. Models may use hundreds of MB."
                : "Transcript and pace only. The optional tone models are not installed."}{" "}
              Large files can exceed browser memory.
            </p>
          ) : (
            <p>
              Uploads media to Flask and saves analysis to your account.{" "}
              {getGeminiKey() ? "Gemini will also receive your recording." : ""}{" "}
              {models &&
                "Whisper: " +
                  models.whisper +
                  " · Voice: " +
                  models.voice +
                  " · Text: " +
                  models.text}
            </p>
          )}
          <button
            className="main"
            onClick={start}
            disabled={!file || !!busy || recording}
          >
            {busy || "Analyze recording"}
            <ChevronRight />
          </button>
        </fieldset>
        {busy && mode === "local" && (
          <button onClick={() => abort.current?.abort()}>Cancel</button>
        )}
        {error && <p role="alert">{error}</p>}
      </article>
      <p>
        <Link to="/sample">Explore the sample without downloading models</Link>
      </p>
    </section>
  );
}
function Library({ user, config }) {
  const [items, set] = useState([]),
    [error, fail] = useState(""),
    [busy, wait] = useState(true);
  useEffect(() => {
    let active = true;
    async function refresh() {
      let rows = (await list()).filter((r) => !/^\d+$/.test(r.id));
      if (active) set(rows);
      if (user) {
        if (config.edge)
          rows = rows.concat(
            (await apiFetch("/reviews")).map((r) => ({
              ...r,
              id: "cloud-" + r.id,
              cloud: true,
            })),
          );
        else
          rows = rows.concat(
            (await getAnalyses()).analyses.map((r) => ({
              ...r,
              name: r.filename,
              date: r.created_at,
              id: String(r.id),
              server: true,
            })),
          );
      }
      if (active)
        set(rows.sort((a, b) => Date.parse(b.date) - Date.parse(a.date)));
    }
    refresh()
      .catch((e) => fail(e.message))
      .finally(() => wait(false));
    return () => {
      active = false;
    };
  }, [config, user]);
  async function discard(r) {
    if (
      !window.confirm(
        "Delete " +
          r.name +
          " from " +
          (r.cloud
            ? "cloud history"
            : r.server
              ? "your server account and this device"
              : "this device") +
          "?",
      )
    )
      return;
    try {
      if (r.cloud) await del("/reviews/" + r.id.slice(6));
      else {
        if (r.server) await del("/analysis/" + r.id);
        await remove(r.id);
      }
      set(items.filter((a) => a.id !== r.id));
    } catch (e) {
      fail(e.message);
    }
  }
  return (
    <section className="narrow">
      <h1>Library</h1>
      <PracticeHistory server={!!user && !config.edge} />
      <p>Revisit your delivery and compare your pace across recordings.</p>
      {items.length > 1 && (
        <article>
          <h2>Recent speaking pace</h2>
          <p>
            Last {Math.min(items.length, 5)} recordings, newest first. Compare
            similar talks to see how your pace changes.
          </p>
          {items.slice(0, 5).map((r) => (
            <Link key={r.id} to={"/analysis/" + r.id} className="trend">
              <span>{r.name}</span>
              <span className="meter">
                <i style={{ width: Math.min(100, rate(r) / 3) + "%" }} />
              </span>
              {rate(r)} wpm
            </Link>
          ))}
        </article>
      )}
      {error && <p role="alert">{error}</p>}
      {busy ? (
        <p>Loading…</p>
      ) : !items.length ? (
        <article>
          <FileAudio />
          <h2>No recordings yet</h2>
          <p>Analyze a recording to see it here.</p>
          <Link className="btn main" to="/new">
            New recording
          </Link>
        </article>
      ) : (
        items.map((r) => (
          <article className="entry" key={r.id}>
            {r.cloud ? <Cloud /> : <FileAudio />}
            <Link to={"/analysis/" + r.id}>
              <strong>{r.name}</strong>
              <small>
                {new Date(r.date).toLocaleDateString()} ·{" "}
                {r.cloud ? "Cloud" : r.server ? "Server" : "This device"} ·{" "}
                {format(r.duration)} · {rate(r)} wpm{" "}
                {r.rows && (r.check ? " · ready to open" : " · " + paced(r.rows).filter(flagged).length + " to review")}
              </small>
            </Link>
            <button aria-label={"Delete " + r.name} onClick={() => discard(r)}>
              <Trash2 />
            </button>
          </article>
        ))
      )}
    </section>
  );
}
function Settings({ user, config, setUser }) {
  const [key, set] = useState(getGeminiKey()),
    [msg, show] = useState(
      window.location.search.includes("error=")
        ? "Google sign-in failed. Try again."
        : "",
    );
  async function leave(erase) {
    if (
      erase &&
      !window.confirm(
        "Delete your account and all server history? Local reviews will remain.",
      )
    )
      return;
    try {
      if (erase) {
        const ids = config.edge
          ? []
          : (await getAnalyses()).analyses.map((a) => String(a.id));
        await del("/account");
        await Promise.all(ids.map(remove));
      } else await logout();
      setUser(null);
      setGeminiKey("");
      set("");
      show(erase ? "Account deleted" : "Signed out");
    } catch (e) {
      show(e.message);
    }
  }
  return (
    <section className="narrow">
      <h1>Settings</h1>
      <article>
        <h2>
          <ShieldCheck /> {user?.name || "Guest workspace"}
        </h2>
        <p>
          Browser recordings and reviews remain in this browser until you remove
          them or clear site data. Other users of this browser profile may see
          them. Cloud saves include the transcript and scores only.
        </p>
        {config.google_enabled && user?.auth_provider !== "google" ? (
          <a className="btn main" href="/api/login">
            Continue with Google
          </a>
        ) : (
          !user && <p>Google sign-in is not configured on this host.</p>
        )}
        {user && (
          <div className="row">
            <button onClick={() => leave(false)}>Sign out</button>
            <button onClick={() => leave(true)}>Delete account</button>
          </div>
        )}
      </article>
      <DataChoices config={config} />
      <article>
        <h2>
          <Settings2 /> Gemini coaching
        </h2>
        <p>
          Optional. Chat sends your messages and review text to Google using
          your key. Voice recognition may also use your browser’s speech
          service. Provider usage limits and charges may apply.
        </p>
        <label>
          API key for this tab
          <input
            type="password"
            value={key}
            autoComplete="off"
            onChange={(e) => set(e.target.value)}
          />
        </label>
        <div className="row">
          <button
            className="main"
            onClick={() => {
              setGeminiKey(key);
              show(key ? "Key saved in this tab" : "Key removed");
            }}
          >
            <Check />
            Save
          </button>
          <button
            onClick={() => {
              setGeminiKey("");
              set("");
              show("Key removed");
            }}
          >
            Remove key
          </button>
        </div>
      </article>
      {msg && <p role="status">{msg}</p>}
    </section>
  );
}
// Shown while a study or sharing runs, and afterwards to anyone who took part, so they can still leave.
function DataChoices({ config }) {
  const [mine, set] = useState(choice),
    [taking, count] = useState(enrolled),
    [code, type] = useState(""),
    [msg, say] = useState("");
  if (!config.shared_clips && !config.study && !mine?.donor && !taking) return null;
  function stop() {
    try {
      set(decide("no"));
    } catch (e) {
      set(choice());
      say(e.message);
    }
  }
  async function erase(donor) {
    if (!window.confirm("Delete every clip shared with this code? This cannot be undone.")) return;
    try {
      const n = await removeAll(donor);
      if (!donor || donor === mine?.donor) stop();
      say(n + (n === 1 ? " clip" : " clips") + " deleted");
    } catch (e) {
      say(e.message);
    }
  }
  return (
    <article>
      <h2>
        <LockKeyhole /> Your data choices
      </h2>
      {(config.shared_clips || mine?.donor) && (
        <>
          <p>
            Voice sharing is <b>{config.sharing && agreed() ? "on: lines you rate are shared" : "off"}</b>.
            {mine?.donor && " Keep this code to delete your clips from another browser:"}
          </p>
          {mine?.donor && <input readOnly aria-label="Your deletion code" value={mine.donor} />}
          <div className="row">
            {agreed() ? (
              <button onClick={() => stop()}>Stop sharing</button>
            ) : null}
            {mine?.donor && <button onClick={() => erase()}>Delete my shared clips</button>}
          </div>
          {config.sharing && !agreed() && <ShareChoice onDecide={set} />}
          <label>
            Delete with a code from another browser
            <input value={code} autoComplete="off" onChange={(e) => type(e.target.value.trim())} />
          </label>
          <button disabled={!code} onClick={() => erase(code)}>
            Delete those clips
          </button>
        </>
      )}
      {taking && (
        <>
          <p>You are counted in our page test under a random code.</p>
          <button
            onClick={() =>
              leave()
                .then(() => {
                  count(false);
                  say("Your study answers were deleted");
                })
                .catch((e) => say(e.message))
            }
          >
            Leave and delete my answers
          </button>
        </>
      )}
      <p>
        <Link to="/privacy">Privacy</Link>
      </p>
      {msg && <p role="status">{msg}</p>}
    </article>
  );
}
function Practice() {
  const line = useLocation().state?.line;
  const [take, setTake] = useState();
  return (
    <section className="narrow">
      <h1>Practice</h1>
      <p>Record a second take and listen for one specific change.</p>
      <article>
        <h2>{line ? "Try this line again" : "One-minute pitch"}</h2>
        <blockquote>
          {line?.text ||
            "Describe a problem, explain your solution, then give one reason it matters."}
        </blockquote>
        {line?.around && <p>Original pace · about {line.around} wpm</p>}
        <Recorder onFile={setTake} />
        {take && (
          <Link className="btn main" to="/new" state={{ take }}>
            Analyze this take <ChevronRight />
          </Link>
        )}
      </article>
      <Coach />
    </section>
  );
}
