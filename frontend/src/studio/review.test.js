import { format, subtitles, normalize, flag, locate } from "./review";
test("subtitle carry and duration", () => {
  expect(format(60)).toBe("1:00");
  expect(subtitles([{ text: "Hello", start: 59.9999, end: 61 }])).toContain(
    "00:01:00,000 --> 00:01:01,000",
  );
});
test("gaps and weak evidence", () => {
  const { rows } = normalize({
    transcription_data: [{ text: "Okay.", start: 3, end: 5 }],
  });
  expect(locate(rows, 2)).toBe(-1);
  expect(locate(rows, 3)).toBe(0);
  expect(flag(rows[0])).not.toBe("Matched");
});
