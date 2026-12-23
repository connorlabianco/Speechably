import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Play, Pause, ArrowRight, Check, X, Headphones } from "lucide-react";
import { answer, event, leave, newCode, pickLines, seen, session, signals, tally } from "./study";
import { agreed, decide, send } from "./sharing";

const CHOICES = [
  ["fits", "It fits"],
  ["off", "Something's off"],
  ["unsure", "Not sure"],
];
// One clip and one question. The answer buttons unlock once the clip has been heard.
function Card({ src, from = 0, to, text, onAnswer, onSkip, children, done }) {
  const audio = useRef(),
    [playing, play] = useState(false),
    [heard, hear] = useState(false),
    [busy, wait] = useState(false),
    [broken, breakClip] = useState(false),
    [failed, fail] = useState("");
  const shown = useRef(performance.now()),
    outcome = useRef();
  useEffect(() => {
    if (done) outcome.current?.focus(); // the buttons are gone, so move on to what replaced them
  }, [done]);
  function finish() {
    audio.current.pause();
    hear(true);
  }
  function toggle() {
    const a = audio.current;
    if (!a.paused) return a.pause();
    if (a.currentTime < from || (to && a.currentTime >= to - 0.05) || a.ended) a.currentTime = from;
    fail("");
    a.play().catch(() => {
      breakClip(true);
      fail("This clip could not be played.");
    });
  }
  async function reply(value) {
    wait(true);
    fail("");
    try {
      await onAnswer(value, Math.min(3600000, Math.round(performance.now() - shown.current)));
    } catch (e) {
      fail(e.status ? e.message : "No connection. Your answer was not saved. Try again, or skip this clip.");
    } finally {
      wait(false);
    }
  }
  return (
    <article className="listen">
      <audio
        ref={audio}
        src={src}
        preload="auto"
        onPlay={() => play(true)}
        onPause={() => play(false)}
        onEnded={() => hear(true)}
        onTimeUpdate={(e) => {
          if (to && e.currentTarget.currentTime >= to) finish();
        }}
        onError={() => {
          breakClip(true);
          fail("This clip could not be loaded.");
        }}
      />
      <div className="say">
        <button className="play" aria-label={playing ? "Pause" : "Play clip"} onClick={toggle}>
          {playing ? <Pause /> : <Play />}
        </button>
        <blockquote>{text}</blockquote>
      </div>
      {done ? (
        <div ref={outcome} tabIndex={-1} role="status" className="outcome">
          {children}
        </div>
      ) : (
        <>
          <h3>Did the tone fit the words?</h3>
          <div className="row">
            {CHOICES.map(([value, label]) => (
              <button key={value} disabled={!heard || busy} onClick={() => reply(value)}>
                {label}
              </button>
            ))}
          </div>
          {!heard && <small>Play the clip to answer.</small>}
        </>
      )}
      {failed && <p role="alert">{failed}</p>}
      {failed && !done && (
        <div className="row">
          {broken && (
            <button
              onClick={() => {
                breakClip(false);
                fail("");
                audio.current.load();
              }}
            >
              Load it again
            </button>
          )}
          <button onClick={onSkip}>Skip this clip</button>
        </div>
      )}
    </article>
  );
}

// The opening tutorial: two clips with a known answer, then two everyday ones without.
export function Tutorial({ study, version, onDone }) {
  const [step, go] = useState(0),
    [result, show] = useState(null);
  const clip = study.clips[step],
    last = step === study.clips.length - 1;
  function next() {
    show(null);
    if (!last) return go(step + 1);
    event("tutorial_done");
    seen({ finished: true });
    onDone();
  }
  return (
    <section className="narrow">
      <div className="eyebrow">
        Clip {step + 1} of {study.clips.length}
      </div>
      <h1>Can you hear when the tone doesn't fit the words?</h1>
      <p>
        {clip.known
          ? "Listen to how the line is said, then decide."
          : "This one is a real person in a real meeting. There is no known answer, so go with what you hear. Some of these lines are random."}
      </p>
      <Card
        key={clip.id}
        src={"/models/clips/" + clip.id + ".mp3"}
        text={clip.text}
        done={!!result}
        onSkip={next}
        onAnswer={async (value, ms) => {
          const r = await answer({ clip: clip.id, answer: value, ms, position: step, version });
          show({ ...r, value });
        }}
      >
        {result && (
          <>
            {result.truth ? (
              <p className={"verdict " + (result.value === result.truth ? "good" : "")}>
                {result.value === result.truth ? <Check /> : <X />} {result.why}
              </p>
            ) : (
              <p className="verdict good">
                <Check /> Thanks. Your answer helps us check the app on everyday speech.
              </p>
            )}
            <button className="main" onClick={next}>
              {last ? "Finish" : "Next clip"} <ArrowRight />
            </button>
          </>
        )}
      </Card>
      <button
        className="quiet"
        onClick={() => {
          event("tutorial_skipped", "at " + step);
          seen({ finished: true });
          onDone(true);
        }}
      >
        Skip to the sample review
      </button>
      <Notice />
      <small>
        {clip.known ? (
          <>
            Synthetic speech from <a href="https://arxiv.org/abs/2608.28966">CREMA-ASIS</a>, ODbL.
          </>
        ) : (
          <>
            From the <a href="https://groups.inf.ed.ac.uk/ami/corpus/">AMI Meeting Corpus</a>, CC BY 4.0, shortened and
            set to an even volume.
          </>
        )}
      </small>
    </section>
  );
}
export function Finished() {
  return (
    <section className="narrow">
      <h1>Now check your own voice</h1>
      <p>Record a minute of a talk. Speechably finds the lines where your tone and your words pull apart.</p>
      <div className="row">
        <Link className="btn main" to="/new">
          Try your own recording <ArrowRight />
        </Link>
        <Link className="btn" to="/sample">
          See a sample review
        </Link>
      </div>
      <Notice />
    </section>
  );
}

// Shown while a study runs, on the first page and before a person's own results.
export function Notice() {
  const [gone, hide] = useState(!session()?.session || !!session()?.noticed),
    [msg, say] = useState("");
  if (gone) return msg ? <p role="status">{msg}</p> : null;
  return (
    <aside className="study-note">
      <p>
        We are testing two versions of our first page. The test stores a random code, which version you saw, your
        answers and whether you analyze a recording. For lines you rate, it also stores the app's scores, such as how
        happy or energetic the voice sounded. It does not store your name, your recording or your words.
        The coach is tested in the same way
        {agreed() && ". Voice sharing, which you turned on, is separate"}.{" "}
        <Link to="/privacy">How this works</Link>
      </p>
      <div className="row">
        <button
          onClick={() => {
            seen({ noticed: true });
            hide(true);
          }}
        >
          OK
        </button>
        <button
          onClick={() =>
            leave()
              .then(() => {
                say("Done. You are not counted, and your answers were deleted.");
                hide(true);
              })
              .catch((e) => say(e.message))
          }
        >
          Don't count me
        </button>
      </div>
      {msg && <small>{msg}</small>}
    </aside>
  );
}

// The lines to replay for one review. Kept with the review, so a reload continues where it stopped
// and nothing is asked, saved or shared twice.
export const planCheck = (rows, study) => ({
  step: 0,
  failed: 0,
  talk: newCode(),
  cards: pickLines(rows, { aa: study === "aa" }).map((c) => ({ ...c, line: newCode() })),
});
// Up to four of the person's own lines, before the results so the labels cannot sway them.
export function OwnCheck({ rows, url, config, version, plan, onStep, onDone }) {
  const { cards, step } = plan;
  const sharing = config.sharing && agreed();
  useEffect(() => {
    if (step === 0) event("check_shown", tally(cards));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const card = cards[step],
    line = rows[card.index];
  function advance(failed = plan.failed) {
    if (step + 1 < cards.length) return onStep({ ...plan, step: step + 1, failed });
    event("check_done");
    onDone(failed);
  }
  async function reply(value, ms) {
    if (config.study && session()?.session)
      // Not waited for: a study answer that does not get through must not hold up the person.
      answer({ line: card.line, kind: card.kind, old_flag: card.old_flag, score: card.score, seconds: card.seconds, lean: card.lean, talk: plan.talk, signals: signals(line), answer: value, ms, position: step, version }).catch(() => {});
    let failed = plan.failed;
    if (sharing)
      try {
        await send(await (await fetch(url)).blob(), line, value, version, card.line);
      } catch {
        failed++;
      }
    advance(failed);
  }
  return (
    <section className="narrow">
      <div className="eyebrow">
        Line {step + 1} of {cards.length}
      </div>
      <h1>First, trust your own ear</h1>
      <p>
        Listen to {cards.length === 1 ? "this line" : "these lines"} before you see what the app found. Some are
        picked at random.
        {sharing && " Each line you rate is shared, as you chose. Skip any time."}
      </p>
      <Card
        key={step}
        src={url}
        from={line.start}
        to={line.end}
        text={line.text}
        onAnswer={reply}
        onSkip={() => advance()}
      />
      <button
        className="quiet"
        onClick={() => {
          event("check_skipped", "at " + step);
          onDone(plan.failed);
        }}
      >
        Skip to my results
      </button>
      {config.study && <Notice />}
    </section>
  );
}

// Asked once, before the first recording. Neither answer is preselected and both lead to the same app.
export function ShareChoice({ onDecide }) {
  const [adult, set] = useState(false),
    [failed, fail] = useState("");
  const say = (value) => {
    try {
      onDecide(decide(value));
    } catch (e) {
      fail(e.message);
    }
  };
  return (
    <article className="share">
      <h2>
        <Headphones /> Help improve Speechably?
      </h2>
      <p>
        If you say yes, we save the lines you rate: the audio of your voice, the words, your rating and the app's
        score. We use them to train and test our model and for research. Clips are kept for up to two years, never sold
        and never made public. You can delete them in Settings at any time. The rest of your recording stays on this
        device.
      </p>
      <p>Speechably works the same either way. Only share lines where nobody else is speaking.</p>
      <label className="check">
        <input type="checkbox" checked={adult} onChange={(e) => set(e.target.checked)} />
        I am 18 or older (needed to share)
      </label>
      <div className="row">
        <button disabled={!adult} onClick={() => say("yes")}>
          Yes, share lines I rate
        </button>
        <button onClick={() => say("no")}>No, keep my audio on this device</button>
      </div>
      {failed && <p role="alert">{failed}</p>}
      <Link to="/privacy">Read the details</Link>
    </article>
  );
}
