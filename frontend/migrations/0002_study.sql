-- Listening study and optional voice sharing. Both are off unless STUDY or SHARING is set (docs/STUDY.md).
-- No names, accounts, addresses or IPs. A trial is a random code; a donor code is stored only as a hash.
CREATE TABLE IF NOT EXISTS clips (
  id TEXT PRIMARY KEY,
  seq INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('known','pick','random')),
  truth TEXT CHECK (truth IN ('fits','off')),
  why TEXT,
  score REAL NOT NULL,
  old_flag INTEGER NOT NULL,
  text TEXT NOT NULL,
  source TEXT NOT NULL,
  ratings INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS clip_queue ON clips(kind,seq);
CREATE TABLE IF NOT EXISTS trials (
  id TEXT PRIMARY KEY,
  created INTEGER NOT NULL,
  phase TEXT NOT NULL,
  arm TEXT NOT NULL CHECK (arm IN ('tutorial','sample')),
  returning_visitor INTEGER NOT NULL DEFAULT 0,
  clips TEXT
);
CREATE TABLE IF NOT EXISTS answers (
  trial TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
  item TEXT NOT NULL,
  source TEXT NOT NULL CHECK (source IN ('tutorial','own')),
  kind TEXT NOT NULL CHECK (kind IN ('known','pick','random','new','old')),
  old_flag INTEGER NOT NULL,
  score REAL NOT NULL,
  seconds REAL,
  lean REAL,
  talk TEXT,
  signals TEXT,
  position INTEGER NOT NULL,
  answer TEXT NOT NULL CHECK (answer IN ('fits','off','unsure')),
  ms INTEGER NOT NULL,
  version TEXT NOT NULL,
  created INTEGER NOT NULL,
  PRIMARY KEY (trial,item)
);
-- One row per analyzed recording, with or without flags. Counts only.
CREATE TABLE IF NOT EXISTS talks (
  trial TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
  talk TEXT NOT NULL,
  created INTEGER NOT NULL,
  version TEXT NOT NULL,
  counts TEXT NOT NULL,
  PRIMARY KEY (trial,talk)
);
CREATE TABLE IF NOT EXISTS events (
  trial TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  detail TEXT,
  created INTEGER NOT NULL,
  PRIMARY KEY (trial,name)
);
CREATE TABLE IF NOT EXISTS shares (
  id TEXT PRIMARY KEY,
  donor TEXT NOT NULL,
  line TEXT NOT NULL,
  created INTEGER NOT NULL,
  expires INTEGER NOT NULL,
  bytes INTEGER NOT NULL,
  consent TEXT NOT NULL,
  data TEXT NOT NULL,
  UNIQUE (donor,line)
);
CREATE INDEX IF NOT EXISTS share_expiry ON shares(expires);
