"""
Deterministic coaching feedback (the keyless replacement for
GeminiService.coaching_feedback).

Same return keys: summary, strengths, improvement_areas, coaching_tips,
delivery_alignment. Every sentence comes from a measured number in the
fused timeline, the affect summary or the pace metrics, with timestamps for
the moments worth revisiting. No model is involved, so the output is the same
for the same input.
"""
from typing import Dict, List, Optional

PACE_LOW, PACE_HIGH = 2.0, 3.0          # words per second
FILLER_HIGH, FILLER_LOW = 5.0, 2.0      # per 100 words
FLAT_ENERGY, LIVELY_ENERGY = 0.05, 0.09  # std of voice arousal across utterances (0-1 scale)
INCON_HIGH, INCON_LOW = 0.15, 0.05      # share of analysed speaking time
MAX_ITEMS = 6


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _quote(text: str, n: int = 70) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def _pct(x: float) -> int:
    return int(round(100 * x))


def _extreme_pace(fused: List[Dict], fastest: bool) -> Optional[Dict]:
    rows = [u for u in fused if u.get("n_words", 0) >= 6 and u["end"] - u["start"] >= 2.0]
    if not rows:
        return None
    return (max if fastest else min)(rows, key=lambda u: u.get("wps", 0))


def _filler_hotspot(fused: List[Dict]) -> Optional[Dict]:
    rows = [u for u in fused if u.get("fillers", 0) >= 2]
    return max(rows, key=lambda u: u["fillers"]) if rows else None


def coaching_feedback(fused: List[Dict], summary: Dict, pace: Dict) -> Dict:
    summary = summary or {}
    pace = pace or {}
    strengths: List[str] = []
    improve: List[str] = []
    tips: List[str] = []

    wps = float(pace.get("avg_wps") or 0.0)
    in_range = float(pace.get("pace_in_range_share") or 0.0)
    filler_rate = float(pace.get("filler_rate_per_100_words") or 0.0)
    fillers = int(pace.get("filler_count") or 0)
    long_pauses = int(pace.get("long_pauses") or 0)
    total_words = int(pace.get("total_words") or 0)
    energy = float(summary.get("voice_energy_variation") or 0.0)
    incon = float(summary.get("incongruent_share") or 0.0)
    adds = float(summary.get("voice_adds_share") or 0.0)
    conflicts = summary.get("top_conflicts") or []
    has_words_channel = any(u.get("words") for u in fused)

    # ------------------------------------------------------------ pace
    fast = _extreme_pace(fused, True)
    slow = _extreme_pace(fused, False)
    if wps > PACE_HIGH:
        improve.append(f"You spoke at {wps:.1f} words per second on average, above the 2-3 words/s range "
                       f"that is easy to follow. Only {_pct(in_range)}% of your speaking time was inside it.")
        if fast and fast.get("wps", 0) > PACE_HIGH:
            tips.append(f"Slow down around {_mmss(fast['start'])}, where you hit {fast['wps']:.1f} words/s "
                        f"(\"{_quote(fast['text'])}\"). Breathe at the end of each sentence before starting the next.")
    elif 0 < wps < PACE_LOW:
        improve.append(f"Your average pace was {wps:.1f} words per second, slower than the 2-3 words/s "
                       f"range, and {_pct(in_range)}% of your speaking time was inside it. "
                       "Long stretches this slow can lose listeners.")
        if slow and slow.get("wps", 9) < PACE_LOW:
            tips.append(f"Pick up the pace around {_mmss(slow['start'])} ({slow['wps']:.1f} words/s, "
                        f"\"{_quote(slow['text'])}\"). Rehearse that passage until you can say it without searching for words.")
    elif wps >= PACE_LOW:
        strengths.append(f"Your pace averaged {wps:.1f} words per second, inside the comfortable 2-3 words/s range, "
                         f"and you stayed in it for {_pct(in_range)}% of your speaking time.")
    if in_range and in_range < 0.5 and PACE_LOW <= wps <= PACE_HIGH:
        improve.append(f"Your average pace was fine, but only {_pct(in_range)}% of your speaking time sat in the "
                       "2-3 words/s range: you swung between rushing and dragging.")

    # --------------------------------------------------------- fillers
    if total_words >= 30:
        if filler_rate >= FILLER_HIGH:
            improve.append(f"Filler words made up {filler_rate:.1f} per 100 words ({fillers} in total), "
                           "which is enough to be noticeable.")
            hot = _filler_hotspot(fused)
            if hot:
                tips.append(f"Replace fillers with a silent pause. The worst stretch is around {_mmss(hot['start'])} "
                            f"({hot['fillers']} fillers in \"{_quote(hot['text'])}\"). Record that passage again and "
                            "stop for a beat wherever you would have said \"um\".")
            else:
                tips.append("Replace fillers with a silent pause: stop for a beat wherever you would have said \"um\".")
        elif filler_rate <= FILLER_LOW:
            strengths.append(f"Very few filler words: {filler_rate:.1f} per 100 words ({fillers} in total).")

    # ---------------------------------------------------------- pauses
    if long_pauses >= 3:
        improve.append(f"There were {long_pauses} silences longer than 1.5 seconds. A few deliberate pauses help; "
                       "this many can read as losing your place.")
        tips.append("Mark where you want to pause on purpose (after a key point, before a number). "
                    "Any other gap longer than a second is a place to tighten.")
    elif long_pauses == 0 and total_words >= 30:
        strengths.append("No long dead air: you kept moving without silences over 1.5 seconds.")

    # ----------------------------------------------------- voice energy
    voiced = [u for u in fused if u.get("voice")]
    if len(voiced) >= 3:
        if energy < FLAT_ENERGY:
            improve.append("Your vocal energy barely changed from sentence to sentence, so the delivery can sound flat.")
            low = min(voiced, key=lambda u: u["voice"]["arousal"])
            tips.append(f"Choose your one most important sentence and say it with more energy and a slower, "
                        f"lower start. Your quietest-sounding moment was around {_mmss(low['start'])}.")
        elif energy >= LIVELY_ENERGY:
            strengths.append("Your vocal energy rose and fell across the talk, which keeps listeners engaged.")

    if adds >= 0.15 and has_words_channel:
        strengths.append(f"For {_pct(adds)}% of the analysed time your voice carried feeling that the words alone "
                         "did not, which is expressive delivery doing its job.")

    # ------------------------------------------- tone vs words mismatches
    if not has_words_channel:
        alignment = ("The words could not be rated this time, so tone-versus-words mismatches were not checked. "
                     "Only the voice, pace and pause numbers above are available.")
    elif incon >= INCON_HIGH or (conflicts and incon >= INCON_LOW):
        alignment = (f"Your tone and your words clearly disagreed for {_pct(incon)}% of the analysed speaking time. "
                     "The moments to revisit are listed below.")
    elif conflicts:
        alignment = (f"Mostly aligned: tone and words disagreed for only {_pct(incon)}% of the analysed time, "
                     "but one moment is worth a second listen.")
    else:
        alignment = ("Your tone supported your words: no moment had a reliable mismatch between how it sounded "
                     "and what was said.")
        strengths.append("No reliable tone-versus-words mismatches: your delivery supported what you were saying.")

    for c in conflicts[:3]:
        where = f"{_mmss(c['start'])}-{_mmss(c['end'])}"
        improve.append(f"At {where}, \"{_quote(c.get('text', ''))}\": {c.get('message', 'tone and words disagreed.')}")
    if conflicts:
        top = conflicts[0]
        tips.append(f"Re-record the passage at {_mmss(top['start'])} (\"{_quote(top.get('text', ''), 50)}\") "
                    "and say it out loud first the way you want it to land: if the words are excited, "
                    "let your pitch and volume show it; if they are serious, keep the voice steady.")
        if len(conflicts) > 1:
            others = ", ".join(_mmss(c["start"]) for c in conflicts[1:3])
            alignment += f" Also listen again at {others}."

    # --------------------------------------------------------- summary
    if total_words == 0 and not fused:
        sentence1 = "There was too little speech to coach on."
    else:
        sentence1 = (f"You spoke {total_words} words at {wps:.1f} words per second"
                     f"{' with ' + str(fillers) + ' filler words' if total_words >= 30 else ''}.")
    if not has_words_channel:
        sentence2 = "Voice and pace were analysed; the words were not rated."
    elif conflicts:
        sentence2 = (f"The biggest tone-versus-words mismatch was at {_mmss(conflicts[0]['start'])}"
                     f"{', with ' + str(len(conflicts) - 1) + ' more' if len(conflicts) > 1 else ''}.")
    else:
        sentence2 = "Your tone and words stayed consistent throughout."

    if not strengths:
        strengths.append("You finished a full recording and gave the analysis enough speech to work with. "
                         "Record again after trying one tip below to see what changes.")
    if not improve:
        improve.append("Nothing stood out as a clear problem. To keep growing, vary your pace deliberately: "
                       "slower for key points, quicker for context.")
    if not tips:
        tips.append("Record the same talk again and compare the timeline: aim to keep the voice and words lines "
                    "moving together on your key sentences.")

    return {
        "summary": f"{sentence1} {sentence2}",
        "strengths": strengths[:MAX_ITEMS],
        "improvement_areas": improve[:MAX_ITEMS],
        "coaching_tips": tips[:MAX_ITEMS],
        "delivery_alignment": alignment,
    }
