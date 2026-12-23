-- A/B test of the coach with and without research notes (docs/COACH_TEST.md). No questions, replies or transcripts.
CREATE TABLE IF NOT EXISTS coach_people (
  trial TEXT PRIMARY KEY REFERENCES trials(id) ON DELETE CASCADE,
  arm TEXT NOT NULL CHECK (arm IN ('notes','plain')),
  created INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS coach_replies (
  trial TEXT NOT NULL REFERENCES coach_people(trial) ON DELETE CASCADE,
  reply TEXT NOT NULL,
  position INTEGER NOT NULL,
  ok INTEGER NOT NULL,
  ms INTEGER NOT NULL,
  cited INTEGER NOT NULL,
  talks INTEGER NOT NULL,
  model TEXT,
  version TEXT NOT NULL,
  created INTEGER NOT NULL,
  vote TEXT CHECK (vote IN ('up','down')),
  voted INTEGER,
  PRIMARY KEY (trial,reply)
);
