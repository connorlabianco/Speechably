import { openDB } from "idb";
let connection;
const database = () =>
  connection ||
  (connection = openDB("speechably-studio", 2, {
    upgrade(db, previous) {
      if (previous < 1) {
        db.createObjectStore("reviews");
        db.createObjectStore("media");
      }
      db.createObjectStore("conversations", { keyPath: "id" });
    },
  }));
export const conversations = {
  async all() {
    return (await (await database()).getAll("conversations")).sort((a, b) =>
      b.created_at.localeCompare(a.created_at),
    );
  },
  async get(id) {
    return (await database()).get("conversations", id);
  },
  async remove(id) {
    return (await database()).delete("conversations", id);
  },
  async add(transcript) {
    const turns = transcript.filter((m) => m.role === "user");
    const words = turns.flatMap((m) => m.text.trim().split(/\s+/));
    const filler = words.filter((w) =>
      /^(um+|uh+|erm+)[.,?!]?$/i.test(w),
    ).length;
    const summary =
      turns.length +
      " responses · " +
      Math.round(words.length / turns.length) +
      " words per response · " +
      filler +
      " written fillers (um, uh, erm). Speech recognition may omit fillers.";
    return (await database()).add("conversations", {
      id: "local-" + crypto.randomUUID(),
      created_at: new Date().toISOString(),
      transcript,
      summary,
    });
  },
};
export async function save(id, review, file) {
  const db = await database(),
    tx = db.transaction(["reviews", "media"], "readwrite");
  tx.objectStore("reviews").put(review, id);
  if (file) tx.objectStore("media").put(file, id);
  await tx.done;
}
export async function list() {
  const db = await database(),
    tx = db.transaction("reviews");
  const [ids, items] = await Promise.all([
    tx.store.getAllKeys(),
    tx.store.getAll(),
  ]);
  return items
    .map((item, i) => ({ ...item, id: ids[i] }))
    .sort((a, b) => Date.parse(b.date) - Date.parse(a.date));
}
export async function load(id) {
  const db = await database();
  return [await db.get("reviews", id), await db.get("media", id)];
}
export async function remove(id) {
  const db = await database(),
    tx = db.transaction(["reviews", "media"], "readwrite");
  tx.objectStore("reviews").delete(id);
  tx.objectStore("media").delete(id);
  await tx.done;
}
export async function peaks(file) {
  const raw = await file.arrayBuffer();
  const audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(raw);
  const x = audio.getChannelData(0);
  return Array.from({ length: 240 }, (_, i) => {
    let sum = 0;
    for (
      let j = Math.floor((i * x.length) / 240);
      j < ((i + 1) * x.length) / 240;
      j++
    )
      sum += x[j] * x[j];
    return Math.sqrt((sum * 240) / x.length);
  });
}
