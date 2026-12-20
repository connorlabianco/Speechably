import { wav } from "./inference";

test("playback WAV holds the decoded samples at 16 kHz", async () => {
  const samples = Float32Array.from([0, 0.5, -0.5, 2]);
  const blob = wav(samples);
  const view = new DataView(
    await new Promise((done) => {
      const r = new FileReader();
      r.onload = () => done(r.result);
      r.readAsArrayBuffer(blob);
    }),
  );
  const text = (at) => String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(at + i)));
  expect(blob.type).toBe("audio/wav");
  expect(text(0) + text(8) + text(36)).toBe("RIFFWAVEdata");
  expect(view.getUint32(24, true)).toBe(16000);
  expect(view.getUint32(40, true)).toBe(8);
  expect([0, 1, 2, 3].map((i) => view.getInt16(44 + 2 * i, true))).toEqual([0, 16383, -16383, 32767]);
});
