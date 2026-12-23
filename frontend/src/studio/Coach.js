import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Mic, Square, Send, MessagesSquare, Download, ThumbsUp, ThumbsDown } from "lucide-react";
import { getGeminiKey } from "../services/geminiKey";
import { conversations, list } from "./storage";
import { download } from "./review";
import { coachGroup, logReply, newCode, rateReply } from "./study";
import { findNotes, startSearch, stopSearch } from "./coachSearch";
import {
  instruction,
  checkCitations,
  plain,
  pastTalks,
  talkSources,
  searchText,
} from "./coachContext";

export function Recorder({ onFile, onBusy }) {
  const control = useRef(),
    preview = useRef(),
    [src, set] = useState(),
    [status, change] = useState(""),
    [err, fail] = useState("");
  useEffect(
    () => () => {
      const c = control.current;
      control.current = null;
      c?.stream?.getTracks().forEach((t) => t.stop());
      clearTimeout(c?.timer);
      if (preview.current) URL.revokeObjectURL(preview.current);
    },
    [],
  );
  useEffect(() => {
    onBusy?.(!!status);
  }, [status, onBusy]);
  async function start() {
    if (control.current) return;
    const c = {};
    control.current = c;
    change("Requesting microphone");
    fail("");
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
        throw Error(
          "Recording requires a supported browser on HTTPS or localhost.",
        );
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const close = () => stream.getTracks().forEach((t) => t.stop());
      if (control.current !== c) {
        close();
        return;
      }
      c.stream = stream;
      const rec = (c.rec = new MediaRecorder(stream)),
        chunks = [];
      rec.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      rec.onerror = () => {
        close();
        fail("Recording interrupted. Check your microphone and retry.");
        change("");
        control.current = null;
      };
      rec.onstop = () => {
        close();
        clearTimeout(c.timer);
        if (control.current !== c) return;
        control.current = null;
        change("");
        if (!chunks.length) {
          fail("No sound recorded. Try again.");
          return;
        }
        const ext = rec.mimeType.includes("mp4")
          ? "m4a"
          : rec.mimeType.includes("ogg")
            ? "ogg"
            : "webm";
        const file = new File(
          chunks,
          "Rehearsal " +
            new Date().toISOString().slice(0, 19).replaceAll(":", "-") +
            "." +
            ext,
          { type: rec.mimeType },
        );
        if (preview.current) URL.revokeObjectURL(preview.current);
        preview.current = URL.createObjectURL(file);
        set(preview.current);
        onFile?.(file);
      };
      rec.start();
      change("Recording");
      c.timer = setTimeout(() => {
        if (rec.state === "recording") rec.stop();
      }, 899000);
    } catch (e) {
      c.stream?.getTracks().forEach((t) => t.stop());
      control.current = null;
      change("");
      fail(
        e.name === "NotAllowedError"
          ? "Allow microphone access in your browser, then try again."
          : e.message,
      );
    }
  }
  return (
    <div className="recorder">
      <div className="row">
        {status === "Recording" ? (
          <button type="button" onClick={() => control.current.rec.stop()}>
            <Square />
            Stop recording
          </button>
        ) : (
          <button type="button" disabled={!!status} onClick={start}>
            <Mic />
            {status || "Record with microphone"}
          </button>
        )}
        {src && (
          <a href={src} className="btn" download="Rehearsal">
            <Download />
            Download
          </a>
        )}
      </div>
      {src && <audio controls src={src} />}
      {err && <p role="alert">{err}</p>}
    </div>
  );
}

async function answer(review, messages, sources, signal) {
  const body = {
    system_instruction: { parts: [{ text: instruction(review, sources) }] },
    contents: messages.slice(-20).map((m) => ({
      role: m.role,
      // Citation numbers belong to the sources of one reply, so older ones are dropped.
      parts: [{ text: m.role === "model" ? plain(m.text) : m.text }],
    })),
  };
  for (const model of [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
  ]) {
    const response = await fetch(
      "https://generativelanguage.googleapis.com/v1beta/models/" +
        model +
        ":generateContent",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": getGeminiKey(),
        },
        body: JSON.stringify(body),
        signal,
      },
    );
    if (response.status === 404) continue;
    if (!response.ok)
      throw Error(
        response.status === 429
          ? "Gemini usage limit reached. Try again later."
          : response.status < 500
            ? "Gemini rejected the request. Check your API key and access."
            : "Gemini unavailable. Retry in a moment.",
      );
    const data = await response.json();
    const text = data.candidates?.[0]?.content?.parts
      ?.map((p) => p.text)
      .join(" ");
    if (!text) throw Error("No reply received. Try a different question.");
    return { ...checkCitations(text, sources), model };
  }
  throw Error("No supported Gemini model is available for this key.");
}
const recognitionErrors = {
  "no-speech": "No speech detected. Try speaking closer to your microphone.",
  network: "Speech service offline. You can still type your question.",
  "not-allowed": "Microphone permission denied. Allow access or use text chat.",
  "service-not-allowed": "Voice recognition is unavailable. Use text chat.",
  "audio-capture": "Microphone unavailable. Check your input device.",
};
const written = (messages) =>
  messages
    .map((m) =>
      [
        m.role + ": " + m.text,
        ...(m.sources || []).map(
          (s, i) => "  [" + (i + 1) + "] " + s.title + " " + new URL(s.url, window.location.origin),
        ),
      ].join("\n"),
    )
    .join("\n");
export default function Coach({ review, id, config }) {
  const [saved, setSaved] = useState();
  const [state, set] = useState("Ready"),
    [err, fail] = useState(""),
    [input, type] = useState(""),
    [messages, update] = useState([]),
    [talks, setTalks] = useState([]),
    [past, includePast] = useState(false),
    [group, setGroup] = useState();
  const joined = useRef(),
    stored = useRef({});
  const run = useRef(),
    history = useRef([]),
    feed = useRef();
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  function cancel() {
    const c = run.current;
    run.current = null;
    if (!c) return;
    clearTimeout(c.timer);
    c.req?.abort();
    c.mic?.abort();
    if (c.voice) window.speechSynthesis?.cancel();
  }
  useEffect(
    () => () => {
      cancel();
      stopSearch();
    },
    [],
  );
  // The group is settled before the first question. In a test, both groups see the same page.
  const testing = Boolean(review && getGeminiKey()) && config;
  useEffect(() => {
    if (!testing) return;
    let open = true;
    joined.current = coachGroup(testing);
    joined.current.then((g) => open && setGroup(g));
    return () => {
      open = false;
    };
  }, [testing]);
  async function rate(m, vote) {
    fail("");
    try {
      await stored.current[m.id];
      await rateReply(m.id, vote);
      history.current = history.current.map((x) => (x.id === m.id ? { ...x, vote } : x));
      update(history.current);
    } catch {
      fail("Your rating was not saved. Try again.");
    }
  }
  useEffect(() => {
    let open = true;
    if (review)
      list()
        .then((all) => open && setTalks(pastTalks(all, review, id)))
        .catch(() => {});
    return () => {
      open = false;
    };
  }, [review, id]);
  useEffect(() => {
    if (feed.current) feed.current.scrollTop = feed.current.scrollHeight;
  }, [messages]);
  function end(msg = "") {
    cancel();
    set("Ready");
    fail(msg);
  }
  function listen() {
    if (run.current) return;
    const c = { voice: true };
    run.current = c;
    fail("");
    set("Starting microphone");
    try {
      const mic = (c.mic = new SR());
      mic.lang = "en-US";
      mic.continuous = false;
      mic.interimResults = false;
      mic.onstart = () => {
        if (c === run.current) set("Listening");
      };
      mic.onerror = (e) => {
        if (c === run.current)
          end(
            recognitionErrors[e.error] ||
              "Speech input failed. Use text or retry.",
          );
      };
      mic.onend = () => {
        if (c === run.current)
          end("No speech received. Retry or type a question.");
      };
      mic.onresult = (e) => {
        if (c !== run.current) return;
        const text = e.results[0][0].transcript.trim();
        if (!text) return end("No speech received.");
        cancel();
        send(text, true);
      };
      c.timer = setTimeout(() => {
        if (c === run.current)
          end("Listening timed out. Try a shorter question.");
      }, 35000);
      mic.start();
    } catch {
      end("Could not start speech recognition. Use text or retry.");
    }
  }
  async function send(text, voice = false) {
    if (run.current || !text.trim()) return;
    const c = { voice, req: new AbortController() };
    run.current = c;
    const pending = [...history.current, { role: "user", text: text.trim() }];
    update(pending);
    type("");
    set("Thinking");
    fail("");
    const asked = performance.now();
    const mine = review ? await (joined.current || coachGroup(config)) : {};
    if (run.current !== c) return;
    const position = history.current.filter((m) => m.role === "model").length;
    const log = (reply, more) =>
      mine.counted &&
      logReply({ reply, position, talks: past, ms: Math.min(600000, Math.round(performance.now() - asked)), ...more });
    try {
      let sources = [];
      if (review) {
        const query = searchText(pending);
        sources = mine.notes ? await findNotes(query) : [];
        if (past) sources = [...sources, ...talkSources(talks, query)];
        if (run.current !== c) return;
      }
      c.timer = setTimeout(() => c.req.abort(), 30000);
      const { model, ...reply } = await answer(review, pending, sources, c.req.signal);
      if (run.current !== c) return;
      clearTimeout(c.timer);
      if (mine.counted) {
        reply.id = newCode();
        const cited = reply.sources.filter((s) => s.kind === "note").length;
        // Not waited for here, so a slow connection never holds back the reply. A rating waits for it.
        stored.current[reply.id] = log(reply.id, { ok: true, cited, model });
      }
      history.current = [...pending, { role: "model", ...reply }];
      setSaved(null);
      update(history.current);
      if (!voice) return end();
      if (!window.speechSynthesis)
        return end("Speech output unavailable. Read the reply above.");
      set("Speaking");
      const u = new SpeechSynthesisUtterance(plain(reply.text));
      u.onend = () => {
        if (run.current === c) {
          clearTimeout(c.timer);
          run.current = null;
          listen();
        }
      };
      u.onerror = () => {
        if (run.current === c)
          end("Could not play speech. Read the reply above.");
      };
      c.timer = setTimeout(() => {
        if (run.current === c) end("Speech playback timed out.");
      }, 60000);
      window.speechSynthesis.speak(u);
    } catch (e) {
      if (run.current === c) {
        log(newCode(), { ok: false, cited: 0, model: null });
        update(history.current);
        type(text);
        end(
          e.name === "AbortError" ? "Coach timed out. Try again." : e.message,
        );
      }
    }
  }
  return (
    <article className="coach">
      <h2>
        <MessagesSquare /> {review ? "Ask your coach" : "Practice conversation"}
      </h2>
      {!getGeminiKey() ? (
        <>
          <p>
            Add your own Gemini key to start a text or voice conversation.{" "}
            {review
              ? "Your delivery notes and replay tools work without one."
              : "You can record and review your own take above."}
          </p>
          <Link className="btn" to="/settings">
            Set up coaching
          </Link>
        </>
      ) : (
        <>
          <p>
            Chat sends {review ? "your full transcript, its labels and your " : "your "}
            messages to Gemini.
            Voice uses your browser’s speech service and listens again after
            each reply.
          </p>
          {review && (
            <p>
              The coach may link to published studies under a reply. To find
              them, the first question may download a 23 MB search model.
            </p>
          )}
          {group?.counted && (
            <p>
              We are comparing two versions of this coach. We store which one
              you have, your thumbs up or down and how long replies take, never
              your messages. You can leave in <Link to="/settings">Settings</Link>.
            </p>
          )}
          {talks.length > 0 && (
            <label className="check">
              <input
                type="checkbox"
                checked={past}
                disabled={state !== "Ready"}
                onChange={(e) => includePast(e.target.checked)}
              />
              <span>
                Use my past talks ({talks.length}). Sends a summary of recent
                talks and any matching lines to Gemini.
              </span>
            </label>
          )}
          <div className="feed" ref={feed}>
            {messages.map((m, i) => (
              <p key={i}>
                <b>{m.role === "user" ? "You" : "Coach"}</b> {m.text}
                {m.sources?.map((s, n) => (
                  <a
                    className="source"
                    key={n}
                    href={s.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    [{n + 1}] {s.kind === "talk" ? "Your talk: " : ""}
                    {s.title}
                  </a>
                ))}
                {m.id && (
                  <span className="rate" role="group" aria-label="Was this reply helpful?">
                    <small>Helpful?</small>
                    <button aria-label="Helpful" aria-pressed={m.vote === "up"} onClick={() => rate(m, "up")}>
                      <ThumbsUp />
                    </button>
                    <button aria-label="Not helpful" aria-pressed={m.vote === "down"} onClick={() => rate(m, "down")}>
                      <ThumbsDown />
                    </button>
                  </span>
                )}
              </p>
            ))}
          </div>
          <form
            className="row"
            onSubmit={(e) => {
              e.preventDefault();
              send(input);
            }}
          >
            <input
              aria-label="Message coach"
              placeholder={
                review
                  ? "How can I improve my pacing?"
                  : "Let’s practice a job interview."
              }
              value={input}
              maxLength="2000"
              onFocus={() => group?.notes && startSearch()}
              onChange={(e) => type(e.target.value)}
            />
            <button
              className="main"
              disabled={!input.trim() || state !== "Ready"}
              aria-label="Send"
            >
              <Send />
            </button>
          </form>
          <div className="row">
            {state !== "Ready" ? (
              <button onClick={() => end()}>
                <Square />
                Stop
              </button>
            ) : SR ? (
              <button onClick={listen}>
                <Mic />
                Start voice
              </button>
            ) : (
              <small>Voice recognition unavailable. Text chat is ready.</small>
            )}
            <small role="status">{state}</small>
            {!review &&
              messages.length >= 2 &&
              state === "Ready" &&
              (saved ? (
                <Link to={"/practice-analysis/" + saved}>
                  View saved practice
                </Link>
              ) : (
                <>
                  <button
                    onClick={() =>
                      send(
                        "Give me concise feedback on my responses so far, including one strength and one concrete change.",
                      )
                    }
                  >
                    Get feedback
                  </button>
                  <button
                    onClick={() =>
                      conversations
                        .add(history.current)
                        .then(setSaved)
                        .catch((e) => fail(e.message))
                    }
                  >
                    Save to device
                  </button>
                </>
              ))}
            {messages.length > 0 && (
              <button
                onClick={() =>
                  download(
                    "Practice.txt",
                    written(messages),
                  )
                }
              >
                Save text
              </button>
            )}
          </div>
          {err && <p role="alert">{err}</p>}
        </>
      )}
    </article>
  );
}
