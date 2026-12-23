import React, { useState } from "react";
import { ThumbsUp, ThumbsDown } from "lucide-react";
import { newCode, react } from "./study";
import { MODEL } from "./review";

const ASK = {
  strong: "We heard a mismatch. Do you agree?",
  possible: "We may have heard a mismatch. Do you agree?",
  match: "We heard tone that fits the words. Do you agree?",
  neutral: "Did your voice sound neutral here?",
  fast: "Does this part feel too fast?",
  unsure: "We couldn't tell. How did it sound to you?",
};
const HEARD = [
  ["fits", "It fit"],
  ["off", "Something's off"],
  ["unsure", "Not sure"],
];
// A reaction to one line's label. "Can't tell" makes no claim to agree with, so it asks instead.
export default function Feedback({ line, label, version = MODEL, saved, played, onSave }) {
  // A reaction saved under another label was about something else.
  const [now, set] = useState(saved?.label === label ? saved : undefined),
    [busy, wait] = useState(false),
    [failed, fail] = useState("");
  async function send(change) {
    const next = { line: newCode(), label, ...now, ...change, played: Boolean(now?.played || played()) };
    wait(true);
    fail("");
    try {
      await react(line, version, next);
      set(next);
      onSave(next);
    } catch {
      fail("Not saved. Try again.");
    } finally {
      wait(false);
    }
  }
  const heard = (
    <div className="row">
      {HEARD.map(([value, text]) => (
        <button key={value} disabled={busy} aria-pressed={now?.heard === value} onClick={() => send({ heard: value })}>
          {text}
        </button>
      ))}
    </div>
  );
  return (
    <section className="feedback" aria-label="Your view of this line">
      <h3>{ASK[label]}</h3>
      {label === "unsure" ? (
        heard
      ) : (
        <div className="row">
          <button
            aria-label="Yes"
            aria-pressed={now?.vote === "agree"}
            disabled={busy}
            onClick={() => send({ vote: "agree", heard: null })}
          >
            <ThumbsUp />
          </button>
          <button
            aria-label="No"
            aria-pressed={now?.vote === "disagree"}
            disabled={busy}
            onClick={() => send({ vote: "disagree" })}
          >
            <ThumbsDown />
          </button>
        </div>
      )}
      {now?.vote === "disagree" && !["neutral", "fast"].includes(label) && (
        <>
          <p>How did it sound to you?</p>
          {heard}
        </>
      )}
      {failed ? <p role="alert">{failed}</p> : now && <p role="status">Thanks. Only your answer and the scores are sent.</p>}
    </section>
  );
}
