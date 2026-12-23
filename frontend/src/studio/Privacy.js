import React from "react";
import { Link } from "react-router-dom";

export default function Privacy({ config }) {
  return (
    <section className="narrow">
      <h1>Privacy</h1>
      <article>
        <h2>Your recordings</h2>
        <p>
          Speechably analyzes your recording inside your browser. The recording, transcript and scores stay in this
          browser until you delete them in the Library or clear site data. Your recording leaves this device only if you
          choose voice sharing, described below{config.mode && !config.edge && ", or select the Python server as the analysis location"}. The first analysis downloads speech models from this site and from
          Hugging Face, and those hosts see your network address as with any download.
        </p>
        <p>
          If you sign in and select Save to cloud, we store that review's transcript and scores with your Google
          account's ID and name. Audio is not included. Deleting the review or your account removes them.
        </p>
        <p>
          The optional Gemini coach sends your messages, the full transcript of the open review and its labels to Google
          with your own key. If you tick "Use my past talks", it also sends a summary of your recent saved talks and any
          of their lines that match your question. That box starts unticked. The search itself runs in your browser.
          Voice input in the coach may send what you say there to your browser's speech service.
        </p>
      </article>
      <article>
        <h2>The page test {config.study ? "(running now)" : "(not running)"}</h2>
        <p>
          While a test runs, new visitors see one of two opening pages at random. We store a random code, which page you
          saw, what you answered about clips and lines, how long an answer took, and whether
          you started and finished an analysis. We do not store your name, your network address, your audio or your
          words. Some lines you are shown are random checks.
        </p>
        <p>
          For lines of your own that you rate, we also store numbers the app worked out: how unhappy, neutral or happy
          the voice and the words seemed, how energetic, positive and dominant the voice sounded, how noisy and clear
          the audio was, and the line's length and number of words. For each recording we store how many lines it had and
          how many were flagged. These numbers describe how you sounded, but your words and your voice cannot be rebuilt
          from them.
        </p>
        <p>
          While the test runs, you can also react to a label in your results. We store your reaction, the label, whether
          you had played the line, the line's length and the numbers above. Reacting never uploads your voice or your
          words, also when voice sharing is on.
        </p>
        {config.coach_test && (
          <p>
            We also compare two versions of the Gemini coach, picked at random. We store which one you have and, for each
            reply, its position, whether it failed, how long it took, how many studies it linked, whether past talks were
            used, the Gemini model and your thumbs up or down. We never store your question, the reply, your transcript or
            your key.
          </p>
        )}
        <p>
          Select "Don't count me", or open <Link to="/settings">Settings</Link>, to leave and delete your answers. If
          your browser sends a Do Not Track or Global Privacy Control signal, you are never counted.
        </p>
      </article>
      <article>
        <h2>Voice sharing {config.sharing ? "(available now)" : "(not available)"}</h2>
        <p>
          Sharing is your choice and off until you say yes. It is for adults only. If you say yes, each line of your own
          recording that you rate in the short check before your results is uploaded: its audio, its words, your rating, the app's score and the app version.
          Nothing else from the recording is sent.
        </p>
        <p>
          We use shared lines to train and test Speechably's models and for research. That includes computing numbers
          from your voice that describe how it sounds. A recording of a voice can identify a person, so clips are kept
          in private storage, are not published and are not sold. Results are only published as totals.
        </p>
        <p>
          Each clip is deleted within two years. You can delete all of yours sooner in{" "}
          <Link to="/settings">Settings</Link>, from any browser if you keep your deletion code. We store only a
          scrambled form of that code, so we cannot recover it for you. A model already trained on a clip is not
          retrained when the clip is deleted, but the clip is not used again.
        </p>
      </article>
      <article>
        <h2>Contact</h2>
        <p>
          Speechably is run by Connor Labianco. Reach him through{" "}
          <a href="https://clabianco.fyi">clabianco.fyi</a> with a question or a request about your data.
        </p>
      </article>
    </section>
  );
}
