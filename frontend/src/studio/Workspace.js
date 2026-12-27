import React, { useState, useRef, useEffect, useMemo } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Play,
  Pause,
  RotateCcw,
  RotateCw,
  Download,
  ChevronDown,
  CloudUpload,
  Search,
  ListFilter,
  MessageSquareText,
  Mic2,
  PenLine,
  Clock3,
  AlignLeft,
  Sparkles,
  Flag,
  Activity,
  ChartNoAxesColumn,
  CheckCheck,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  format,
  paced,
  paceNote,
  note,
  flag,
  flagged,
  extra,
  level,
  SHOWN,
  locate,
  subtitles,
  download,
  count,
} from "./review";
import { save, peaks } from "./storage";
import { apiFetch } from "../services/api";
import { run } from "./inference";
import Coach from "./Coach";
import Feedback from "./Feedback";
import { canReact, feedbackLabel } from "./study";

const colors = {
  "Tone mismatch": "red",
  "Strong mismatch": "red",
  "Possible mismatch": "amber",
  Matched: "green",
  Expressive: "blue",
};
function Badge({ r, all = true }) {
  const text = !all && extra(r) ? "Weaker flag" : flag(r);
  return (
    <span className="badges">
      <span className={"badge " + (colors[text] || "gray")}>{text}</span>
      {r.fast && <span className="badge amber">Fast stretch</span>}
    </span>
  );
}
function Player({ url, duration, rows, audio, time, seek, setTime, stopAt }) {
  const [playing, play] = useState(false),
    [muted, mute] = useState(false),
    [wave, setWave] = useState([]),
    [err, error] = useState(false);
  useEffect(() => {
    let alive = true;
    if (url)
      fetch(url)
        .then((r) => r.blob())
        .then(peaks)
        .then((w) => {
          if (alive) setWave(w);
        })
        .catch(() => {});
    return () => {
      alive = false;
    };
  }, [url]);
  useEffect(() => {
    if (!playing) return;
    const a = audio.current;
    let frame;
    function tick() {
      if (!a || a.paused) return;
      if (a.currentTime >= stopAt.current) {
        const last = stopAt.current - 0.025;
        stopAt.current = Infinity;
        a.pause();
        a.currentTime = Math.max(0, last);
        setTime(a.currentTime);
        return;
      }
      frame = requestAnimationFrame(tick);
    }
    tick();
    return () => cancelAnimationFrame(frame);
  }, [audio, playing, stopAt, setTime]);
  if (!url || err)
    return (
      <article className="missing">
        Playback unavailable. This review has no playable audio on this device.
      </article>
    );
  const max = Math.max(0.001, ...wave);
  const ticks = Array.from({ length: 7 }, (_, i) => (duration * i) / 6);
  return (
    <article className="player">
      <audio
        preload="metadata"
        src={url}
        ref={audio}
        onError={() => error(true)}
        onPlay={() => play(true)}
        onPause={() => play(false)}
        onLoadedMetadata={(e) => {
          e.currentTarget.currentTime = time;
        }}
        onTimeUpdate={(e) => {
          const a = e.currentTarget;
          if (a.currentTime < stopAt.current) setTime(a.currentTime);
        }}
      />
      <div className="transport">
        <button aria-label="Back 5 seconds" onClick={() => seek(time - 5)}>
          <RotateCcw />
        </button>
        <button
          className="play"
          aria-label={playing ? "Pause" : "Play"}
          onClick={() => (playing ? audio.current.pause() : seek(time, true))}
        >
          {playing ? <Pause /> : <Play />}
        </button>
        <button aria-label="Forward 5 seconds" onClick={() => seek(time + 5)}>
          <RotateCw />
        </button>
      </div>
      <div className="track">
        <div className="wave">
          {rows.filter(flagged).map((r) => (
            <span
              key={r.start}
              className={"zone " + (r.outcome !== "mismatch" && r.fast ? "amber" : colors[flag(r)] || "gray")}
              style={{
                left: (100 * r.start) / duration + "%",
                width: (100 * (r.end - r.start)) / duration + "%",
              }}
            />
          ))}
          <svg
            viewBox="0 0 960 84"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            {wave.map((v, i) => {
              const h = 2 + 38 * Math.pow(v / max, 0.68);
              return (
                <path
                  key={i}
                  d={"M" + (i * 4 + 2) + " " + (42 - h) + "v" + 2 * h}
                  stroke={i / 240 < time / duration ? "#057c67" : "#81968f"}
                  strokeWidth="2.6"
                  strokeLinecap="round"
                />
              );
            })}
          </svg>
          <span
            className="cursor"
            style={{ left: Math.min(100, (time / duration) * 100) + "%" }}
          />
          <input
            type="range"
            aria-label="Seek recording"
            min="0"
            step=".01"
            max={duration}
            value={Math.min(time, duration)}
            onChange={(e) => seek(+e.target.value)}
          />
        </div>
        <div className="ticks">
          {ticks.map((t) => (
            <span key={t}>{format(t)}</span>
          ))}
        </div>
      </div>
      <div className="tools">
        <b>
          {format(time)} <span>/ {format(duration)}</span>
        </b>
        <div className="row">
          <button
            aria-label={muted ? "Unmute" : "Mute"}
            onClick={() => {
              audio.current.muted = !muted;
              mute(!muted);
            }}
          >
            {muted ? <VolumeX /> : <Volume2 />}
          </button>
          <select
            aria-label="Playback speed"
            defaultValue="1"
            onChange={(e) => {
              audio.current.playbackRate = +e.target.value;
            }}
          >
            {[0.5, 0.75, 1, 1.25, 1.5, 2].map((n) => (
              <option key={n} value={n}>
                {n}×
              </option>
            ))}
          </select>
        </div>
      </div>
    </article>
  );
}
const dimensions = {
  valence: "Positivity",
  arousal: "Energy",
  dominance: "Assurance",
};
// Energy and assurance are shown for the voice only. For words the model reads strong feeling as energy
// ("I'm so bored" scored 81 of 100), so setting the two side by side was misleading.
const channels = (dim) => (dim === "valence" ? ["voice", "words"] : ["voice"]);
function Compare({ line }) {
  if (!line.voice || !line.words)
    return (
      <p>
        Only pace is available for this line. A comparison requires voice and
        text scores.
      </p>
    );
  return (
    <>
      <div className="legend">
        <span>Voice</span>
        <span>Words</span>
      </div>
      {Object.entries(dimensions).map(([key, label]) => (
        <div className="measure" key={key}>
          <small>{label}</small>
          <div>
            {channels(key).map((k) => (
              <div
                className="meter"
                key={k}
                aria-label={
                  label + " " + k + " " + Math.round(level(line, k, key) * 100)
                }
              >
                <i className={k} style={{ width: 100 * level(line, k, key) + "%" }} />
              </div>
            ))}
          </div>
        </div>
      ))}
      <small>
        The label compares positivity only. Energy and assurance describe your voice. Tone labels are experimental: they
        were tested on acted voices, and have not been shown to help with everyday speech. Trust your ear first.
      </small>
    </>
  );
}
export default function Review({ data, url, id, config, user }) {
  const [review, set] = useState(data),
    { name, duration } = review;
  const rows = useMemo(() => paced(review.rows), [review.rows]);
  const first = id ? 0 : Math.max(0, rows.findIndex(flagged));
  const [all, reveal] = useState(false);
  const [time, setTime] = useState(rows[first].start),
    [index, pick] = useState(first),
    [query, search] = useState(""),
    [filter, limit] = useState(false),
    [tab, show] = useState("Transcript"),
    [draft, edit] = useState(null),
    [busy, wait] = useState(false),
    [message, tell] = useState("");
  const audio = useRef(),
    played = useRef(new Set()),
    stopAt = useRef(Infinity),
    menu = useRef(),
    scroll = useRef(),
    nav = useNavigate();
  const selected = rows[index],
    more = rows.filter(extra).length,
    marks = rows.filter((r) => flagged(r) || (all && extra(r))),
    words = rows.reduce((s, r) => s + count(r.text), 0);
  const current = locate(rows, time);
  useEffect(() => {
    if (current >= 0 && draft === null) pick(current);
    if (current >= 0 && audio.current && !audio.current.paused) played.current.add(current);
    if (!audio.current?.paused && scroll.current) {
      const list = scroll.current,
        item = list.querySelector('[data-index="' + current + '"]');
      if (
        item &&
        (item.offsetTop < list.scrollTop ||
          item.offsetTop + item.offsetHeight >
            list.scrollTop + list.clientHeight)
      )
        list.scrollTop = Math.max(0, item.offsetTop - 40);
    }
  }, [current, draft]);
  const seek = (at, start = false, end = Infinity) => {
    const t = Math.max(0, Math.min(duration, at));
    stopAt.current = end;
    setTime(t);
    if (audio.current) {
      audio.current.currentTime = t;
      if (start)
        audio.current
          .play()
          .catch(() =>
            tell("Unable to play this file. Try a supported audio format."),
          );
    }
  };
  function choose(i, play = false) {
    if (draft !== null) return;
    if (!play) audio.current?.pause();
    pick(i);
    if (play) played.current.add(i);
    seek(rows[i].start, play, play ? rows[i].end : Infinity);
  }
  // Kept with the review on this device, so a reaction still shows after a reload.
  function remember(i, reaction) {
    set((now) => {
      const next = { ...now, feedback: { ...now.feedback, [i]: reaction } };
      save(id, next).catch(() => {});
      return next;
    });
  }
  const visible = rows
    .map((r, i) => ({ r, i }))
    .filter(
      ({ r }) =>
        (!filter || marks.includes(r)) &&
        r.text.toLowerCase().includes(query.trim().toLowerCase()),
    );
  async function update() {
    if (!draft.trim() || busy) return;
    // Nothing changed, so keep the line's scores as they are.
    if (draft.trim() === rows[index].text.trim()) return edit(null);
    wait(true);
    tell("");
    try {
      const next = rows.map((r, i) =>
        i === index ? { ...r, text: draft.trim(), edited: true } : r,
      );
      const change = await run(null, tell, next);
      const result = {
        ...review,
        rows: change.rows,
        summary: null,
        warnings: change.warnings || [],
        feedback: { ...review.feedback, [index]: undefined, [index + "-pace"]: undefined },
      };
      if (!id || id.startsWith("cloud-") || /^\d+$/.test(id)) {
        const key = crypto.randomUUID();
        await save(
          key,
          {
            ...result,
            name: name + " (edited)",
            date: new Date().toISOString(),
          },
          url ? await fetch(url).then((r) => r.blob()) : null,
        );
        nav("/analysis/" + key);
      } else {
        await save(id, result);
        set(result);
      }
      edit(null);
      tell("Saved on this device. Pace updated.");
    } catch (e) {
      tell(e.message);
    } finally {
      wait(false);
    }
  }
  async function sync() {
    if (
      !window.confirm(
        "Save a copy of this transcript and its scores to your cloud library? This does not send any audio.",
      )
    )
      return;
    wait(true);
    try {
      await apiFetch("/reviews", {
        method: "POST",
        json: { ...review, feedback: undefined },
      });
      tell("Saved to your cloud library.");
    } catch (e) {
      tell(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <section className="top">
        <div>
          <div className="eyebrow">{!id ? "Sample review" : review.engine}</div>
          <h1>{name}</h1>
          <div className="metrics">
            <span>
              <Clock3 />
              {format(duration)}
            </span>
            <span>
              <AlignLeft />
              {words} words
            </span>
            <span>
              <Activity />
              {Math.round((words * 60) / duration)} wpm
            </span>
            <span>
              <Flag />
              {marks.length} to review
            </span>
          </div>
        </div>
        <div className="row">
          {id && config.edge && user && !id.startsWith("cloud-") && (
            <button onClick={sync} disabled={busy}>
              <CloudUpload />
              Save to cloud
            </button>
          )}
          <details
            className="export"
            ref={menu}
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget))
                menu.current.open = false;
            }}
          >
            <summary className="btn">
              <Download />
              Export
              <ChevronDown />
            </summary>
            <div
              onClick={() => {
                menu.current.open = false;
              }}
            >
              <button
                onClick={() =>
                  download(name + ".txt", rows.map((r) => r.text).join("\n"))
                }
              >
                Transcript (.txt)
              </button>
              <button onClick={() => download(name + ".srt", subtitles(rows))}>
                Subtitles (.srt)
              </button>
              <button onClick={() => window.print()}>Print / Save PDF</button>
            </div>
          </details>
        </div>
      </section>
      {review.warnings?.map((w, i) => (
        <p className="notice" key={i}>
          {w}
        </p>
      ))}
      <Player
        {...{ audio, duration, rows, url, seek, time, setTime, stopAt }}
      />
      {message && <p role="status">{message}</p>}
      <div className="workspace">
        <article className="paper">
          <div className="tabs">
            {[
              ["Transcript", AlignLeft],
              ["Analysis", ChartNoAxesColumn],
              ["Coach", MessageSquareText],
            ].map(([title, Icon]) => (
              <button
                key={title}
                className={tab === title ? "active" : ""}
                disabled={draft !== null}
                onClick={() => {
                  show(title);
                  audio.current?.pause();
                }}
              >
                <Icon />
                {title}
              </button>
            ))}
          </div>
          {tab === "Transcript" ? (
            <>
              <div className="find">
                <label>
                  <Search />
                  <input
                    type="search"
                    aria-label="Search transcript"
                    placeholder="Search transcript"
                    value={query}
                    disabled={draft !== null}
                    onChange={(e) => search(e.target.value)}
                  />
                </label>
                <button
                  aria-pressed={filter}
                  disabled={draft !== null}
                  onClick={() => limit(!filter)}
                >
                  <ListFilter />
                  {filter ? "Show all" : "Flagged"} <b>{marks.length}</b>
                </button>
              </div>
              <div className="lines" ref={scroll}>
                {visible.map(({ r, i }) => (
                  <div
                    className={"line " + (index === i ? "selected" : "")}
                    data-index={i}
                    key={i}
                  >
                    {draft !== null && index === i ? (
                      <div className="edit">
                        <textarea
                          aria-label="Edit sentence"
                          value={draft}
                          maxLength={2000}
                          onChange={(e) => edit(e.target.value)}
                        />
                        <small>
                          Updates pace and rechecks tone when models and
                          original scores are available. Saves locally.
                        </small>
                        <div className="row">
                          <button disabled={busy} onClick={() => edit(null)}>
                            Cancel
                          </button>
                          <button
                            className="main"
                            disabled={!draft.trim() || busy}
                            onClick={update}
                          >
                            Save edit
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <button
                          className="jump"
                          aria-current={index === i}
                          disabled={draft !== null}
                          onClick={() => choose(i, !!url)}
                        >
                          <time>{format(r.start)}</time>
                          <span>{r.text}</span>
                          <Badge r={r} all={all} />
                        </button>
                        <button
                          className="icon"
                          disabled={draft !== null}
                          aria-label={"Edit line " + (i + 1)}
                          onClick={() => {
                            audio.current?.pause();
                            choose(i);
                            edit(r.text);
                          }}
                        >
                          <PenLine />
                        </button>
                      </>
                    )}
                  </div>
                ))}
                {more > 0 && (
                  <button className="quiet" aria-expanded={all} onClick={() => reveal(!all)}>
                    {all
                      ? "Show only the top " + SHOWN + " tone flags"
                      : "Show " + more + " more tone flag" + (more > 1 ? "s" : "") + ", less certain"}
                  </button>
                )}
                {!visible.length && (
                  <p>
                    No matching lines.{" "}
                    <button
                      onClick={() => {
                        search("");
                        limit(false);
                      }}
                    >
                      Clear filters
                    </button>
                  </p>
                )}
              </div>
            </>
          ) : tab === "Coach" ? (
            <Coach review={review} id={id} config={config} />
          ) : (
            <Analysis {...{ review, choose, index }} />
          )}
        </article>
        <aside>
          <article className="tip">
            <div className="pair">
              <h2>
                <Sparkles />
                Delivery notes
              </h2>
              <div>
                <button
                  className="icon"
                  disabled={!index || draft !== null}
                  aria-label="Previous line"
                  onClick={() => choose(index - 1)}
                >
                  <ChevronLeft />
                </button>
                <button
                  className="icon"
                  disabled={index === rows.length - 1 || draft !== null}
                  aria-label="Next line"
                  onClick={() => choose(index + 1)}
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
            <div className="pair">
              <Badge r={selected} />
              <small>
                {format(selected.start)} – {format(selected.end)}
              </small>
            </div>
            <blockquote>{selected.text}</blockquote>
            <p>{note(selected)}</p>
            {paceNote(selected) && <p>{paceNote(selected)}</p>}
            <div className="row">
              {url && (
                <button className="main" onClick={() => choose(index, true)}>
                  <Play />
                  Replay line
                </button>
              )}
              <Link className="btn" to="/practice" state={{ line: selected }}>
                <Mic2 />
                Practice
              </Link>
            </div>
            {url && canReact(config, id) && feedbackLabel(selected) && (
              <>
                {[[index, feedbackLabel(selected)], ...(selected.fast ? [[index + "-pace", "fast"]] : [])].map(([key, label]) => (
                  <Feedback
                    key={key}
                    line={selected}
                    label={label}
                    version={review.version}
                    saved={review.feedback?.[key]}
                    played={() => played.current.has(index)}
                    onSave={(reaction) => remember(key, reaction)}
                  />
                ))}
              </>
            )}
            <hr />
            <div className="pair">
              <h3>Voice vs. words</h3>
              {selected.around && <small>{selected.around} wpm around here</small>}
            </div>
            <Compare line={selected} />
          </article>
          {!id && (
            <small className="caption">
              A synthetic voice, with the scores this app gave it.{" "}
              <Link to="/new">
                Try your own <ArrowRight />
              </Link>
            </small>
          )}
        </aside>
      </div>
      <section className="print">
        <h2>Transcript and delivery notes</h2>
        {rows.map((r, i) => (
          <div key={i}>
            <b>
              {format(r.start)} · {flag(r)}
              {r.fast && " · Fast stretch"}
            </b>
            <p>{r.text}</p>
            {note(r)}
          </div>
        ))}
        <p>{review.engine}</p>
      </section>
    </>
  );
}
function Analysis({ review, choose, index }) {
  const rows = paced(review.rows);
  const [dim, set] = useState("valence");
  const tips = rows
    .map((r, i) => ({ r, i }))
    .sort((a, b) => Number(flagged(b.r)) - Number(flagged(a.r)))
    .slice(0, 3);
  return (
    <section className="analysis">
      <h2>
        <CheckCheck />
        Where to focus
      </h2>
      {review.summary && <p>{review.summary}</p>}
      {tips.map(({ r, i }) => (
        <button key={i} onClick={() => choose(i)}>
          <time>{format(r.start)}</time>
          {r.fast && !["Strong mismatch", "Possible mismatch"].includes(flag(r)) ? paceNote(r) : note(r)}
        </button>
      ))}
      <h3>Delivery by line</h3>
      <select
        aria-label="Chart dimension"
        onChange={(e) => set(e.target.value)}
      >
        {Object.entries(dimensions).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
        <option value="pace">Pace</option>
      </select>
      {dim !== "pace" && (
        <div className="legend">
          <span>Voice</span>
          {dim === "valence" && <span>Words</span>}
        </div>
      )}
      {rows.map((r, i) => (
        <button
          className={"chart " + (index === i ? "selected" : "")}
          key={i}
          onClick={() => choose(i)}
        >
          <time>{format(r.start)}</time>
          <div>
            {(dim === "pace" ? ["pace"] : channels(dim)).map((k) => {
              const val = k === "pace" ? r.around : level(r, k, dim);
              return (
                <div className="meter" key={k}>
                  <i
                    className={k}
                    style={{
                      width:
                        (val == null
                          ? 0
                          : Math.min(100, k === "pace" ? val / 3 : val * 100)) +
                        "%",
                    }}
                  />
                  <small>
                    {val == null
                      ? "—"
                      : k === "pace"
                        ? val + " wpm"
                        : Math.round(val * 100) + "/100"}
                  </small>
                </div>
              );
            })}
          </div>
          <Badge r={r} />
        </button>
      ))}
      <details>
        <summary>Advanced analysis</summary>
        <p>
          {review.engine}
          {review.elapsedMs
            ? " · " + (review.elapsedMs / 1000).toFixed(1) + " seconds"
            : ""}
        </p>
        <p>
          Selected line · {format(rows[index].start)}. Scores describe delivery,
          not intent. A dash means a signal is unavailable.
        </p>
        <pre>
          {JSON.stringify(
            {
              outcome: rows[index].outcome,
              mismatchScore: rows[index].mismatch_score,
              voiceTone: rows[index].tone,
              wordsTone: rows[index].word_tone,
              earlierVersion: rows[index].status,
              voiceReliability: rows[index].voice_reliability,
              residuals: rows[index].residual_z,
            },
            null,
            2,
          )}
        </pre>
      </details>
    </section>
  );
}
