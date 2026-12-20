import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getPracticeSessions, getPracticeSessionById } from "../services/api";
import { conversations } from "./storage";

export function PracticeHistory({ server }) {
  const [items, set] = useState([]),
    [error, fail] = useState("");
  useEffect(() => {
    let active = true;
    async function read() {
      const local = await conversations.all();
      if (active) set(local);
      if (server) {
        const remote = await getPracticeSessions();
        if (active) set([...local, ...remote.sessions]);
      }
    }
    read().catch((e) => fail(e.message));
    return () => {
      active = false;
    };
  }, [server]);
  async function remove(id) {
    if (!window.confirm("Delete this practice conversation from this device?"))
      return;
    await conversations.remove(id);
    set(items.filter((s) => s.id !== id));
  }
  return (
    <>
      {error && <p role="alert">{error}</p>}
      {items.length > 0 && (
        <article>
          <h2>Practice conversations</h2>
          {items.map((s) => (
            <div className="pair session" key={s.id}>
              <Link to={"/practice-analysis/" + s.id}>
                {new Date(s.created_at).toLocaleString()} ·{" "}
                {s.transcript ? "This device" : "Server"}
              </Link>
              {s.transcript && (
                <button onClick={() => remove(s.id)}>Delete</button>
              )}
            </div>
          ))}
        </article>
      )}
    </>
  );
}
export function Conversation() {
  const { id } = useParams();
  const [data, set] = useState(),
    [error, fail] = useState("");
  useEffect(() => {
    (id.startsWith("local-")
      ? conversations.get(id)
      : getPracticeSessionById(id)
    )
      .then((s) => (s ? set(s) : fail("Conversation unavailable.")))
      .catch((e) => fail(e.message));
  }, [id]);
  return (
    <section className="narrow">
      <Link to="/history">Back to library</Link>
      <h1>Practice review</h1>
      {error ? (
        <p role="alert">{error}</p>
      ) : data ? (
        <article>
          <small>{new Date(data.created_at).toLocaleString()}</small>
          <p>{data.summary}</p>
          {data.transcript?.map((m, i) => (
            <p key={i}>
              <strong>{m.role === "user" ? "You" : "Coach"}</strong> {m.text}
            </p>
          ))}
          {["key_strengths", "improvement_areas"].map(
            (k) =>
              data[k]?.length > 0 && (
                <div key={k}>
                  <h3>{k === "key_strengths" ? "Strengths" : "Next steps"}</h3>
                  {data[k].map((s, i) => (
                    <p key={i}>
                      {typeof s === "string" ? s : JSON.stringify(s)}
                    </p>
                  ))}
                </div>
              ),
          )}
          {data.conversational_flow_score != null && (
            <p>
              Flow score {data.conversational_flow_score} · Filler words{" "}
              {data.filler_word_count}
            </p>
          )}
        </article>
      ) : (
        <p>Loading…</p>
      )}
    </section>
  );
}
