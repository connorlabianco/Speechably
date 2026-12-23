-- Reactions to the label on a person's own line (docs/STUDY.md). Given after the label was seen, so they are kept apart
-- from the study's answers and never used to measure accuracy. No words, no audio.
CREATE TABLE IF NOT EXISTS feedback (
  trial TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
  line TEXT NOT NULL,
  label TEXT NOT NULL CHECK (label IN ('strong','possible','match','neutral','fast','unsure')),
  vote TEXT CHECK (vote IN ('agree','disagree')),
  heard TEXT CHECK (heard IN ('fits','off','unsure')),
  played INTEGER NOT NULL,
  score REAL NOT NULL,
  seconds REAL NOT NULL,
  signals TEXT,
  version TEXT NOT NULL,
  created INTEGER NOT NULL,
  changed INTEGER NOT NULL,
  PRIMARY KEY (trial,line)
);
