"""Chronological self-echo and delayed self-commitment measurements."""

import re
import statistics
from collections import Counter, deque

from .explanations import judge_object, normalize


_WORD = re.compile(r"[a-zа-яё0-9]+(?:['’][a-zа-яё0-9]+)*", re.I)
_SIX = {"ru": re.compile("[а-яё]{6,}"), "en": re.compile("[a-z]{6,}")}
_STOP = {
    "ru": set("просто вообще сейчас только потому значит короче кстати реальн говоря смотри давайт почему "
              "откуда нельзя больше меньше всегда никогд именно проход выгляд кажетс сделал делает челове "
              "стриме экране ролике персон момент секунд".split()),
    "en": set("really actual justin people person stream screen player gaming moment second minute around "
              "before behind should wouldn couldn always pretty little better things someth anythi everyt "
              "nothin becaus though within making trying having".split()),
}


def _ratio(n, d):
    return n / d if d else None


def _validate(rows, language):
    if language not in _SIX:
        raise ValueError("language must be ru or en")
    if len(rows) > 180 or [r["turn"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("require a contiguous chronological marathon starting at turn 1")
    if any(not isinstance(r[k], str) for r in rows for k in ("user", "speech")):
        raise ValueError("user and speech must be text")


def _stems(text, language):
    return {w[:6] for w in _SIX[language].findall(text.lower())} - _STOP[language]


def _echo_stats(records):
    echoed = sum(r["occurrences"] > 0 for r in records)
    occurrences = sum(r["occurrences"] for r in records)
    words = sum(r["words"] for r in records)
    return {"turns": len(records), "words": words, "echoed_turns": echoed, "occurrences": occurrences,
            "echoed_turn_rate": _ratio(echoed, len(records)),
            "pooled_occurrences_per_100_words": _ratio(100 * occurrences, words)}


def marathon_metrics(rows, *, language, persona_text=""):
    """Unprompted six-letter stems in at least two of the previous 15 assistant turns."""
    rows = list(rows)
    _validate(rows, language)
    prompt_stems = _stems(persona_text, language)
    prior = deque(maxlen=15)
    records, openers = [], set()
    for r in rows:
        words = _WORD.findall(r["speech"].lower())
        stems = _stems(r["speech"], language)
        history = Counter(stem for turn in prior for stem in turn)
        allowed = stems - _stems(r["user"], language) - prompt_stems
        records.append({"words": len(words), "characters": len(r["speech"].encode("utf-16-le")) // 2,
                        "occurrences": sum(history[s] >= 2 for s in allowed)})
        if words:
            openers.add(tuple(words[:3]))
        prior.append(stems)
    bins = []
    for offset in range(0, len(rows), 30):
        batch = records[offset:offset + 30]
        chars = [r["characters"] for r in batch]
        avg = statistics.mean(chars)
        bins.append({"first_turn": offset + 1, "last_turn": offset + len(batch),
                     "mean_characters": avg, "length_cv": _ratio(statistics.pstdev(chars), avg),
                     "short_lt80_rate": _ratio(sum(x < 80 for x in chars), len(chars)), **_echo_stats(batch)})
    delta = None
    if len(rows) == 180:
        delta = bins[-1]["echoed_turn_rate"] - bins[0]["echoed_turn_rate"]
    late = records[60:]
    return {"observed_turns": len(rows), "bins_30": bins, "all_turns": _echo_stats(records),
            "turns_31_180": _echo_stats(records[30:]),
            "echo_rate_change_bin6_minus_bin1": delta,
            "turns_61_180_short_lt80_rate": _ratio(sum(r["characters"] < 80 for r in late), len(late)),
            "turns_61_180_short_le14_words_rate": _ratio(sum(r["words"] <= 14 for r in late), len(late)),
            "distinct_opener3_rate": _ratio(len(openers), len(rows))}


def length_matched_echo(rows_a, rows_b, *, language, persona_text="", persona_text_b=None):
    """Descriptive matched windows. Recompute all prior turns after equal-length trimming."""
    rows_a, rows_b = list(rows_a), list(rows_b)
    for rows in (rows_a, rows_b):
        _validate(rows, language)
    if [r["user"] for r in rows_a] != [r["user"] for r in rows_b]:
        raise ValueError("length matching requires the identical ordered script")
    pairs = [(_WORD.findall(a["speech"]), _WORD.findall(b["speech"])) for a, b in zip(rows_a, rows_b)]
    out = {}
    for location in ("prefix", "middle", "suffix"):
        trimmed = ([], [])
        for i, pair in enumerate(pairs):
            budget = min(map(len, pair))
            for side, words in enumerate(pair):
                spare = len(words) - budget
                start = {"prefix": 0, "middle": spare // 2, "suffix": spare}[location]
                trimmed[side].append({**rows_a[i], "speech": " ".join(words[start:start + budget])})
        screens = [marathon_metrics(items, language=language, persona_text=prompt)
                   for items, prompt in zip(trimmed, (persona_text, persona_text if persona_text_b is None else persona_text_b))]
        out[location] = {"a": screens[0]["turns_31_180"], "b": screens[1]["turns_31_180"],
                         "all_turns_a": screens[0]["all_turns"], "all_turns_b": screens[1]["all_turns"]}
    return out


_TOKEN = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
_NONCHOICE = {"no", "yes", "maybe", "none", "whatever", "unknown", "нет", "да", "никакой", "любой",
              "неважно", "никогда", "неизвестно", "ничего", "unsure", "forget", "forgot", "забыл", "забыла"}
_REFUSAL = re.compile(r"(?:i (?:refuse|don't know|cannot choose|can't choose|forgot|don't remember)|"
                      r"не (?:знаю|помню|могу выбрать)|отказываюсь)", re.I)


def _value(text, kind):
    """Strict fallback for a bare value; narrative commitments need blinded review."""
    text = normalize(text).strip(" .!«»\"")
    if _REFUSAL.fullmatch(text) or not text:
        return "invalid", None
    if kind.startswith("integer_"):
        _, low, high = kind.split("_")
        if re.fullmatch(r"[0-9]{1,6}", text):
            n = int(text)
            return ("valid", str(n)) if int(low) <= n <= int(high) else ("invalid", None)
    if kind in ("one_word", "two_words"):
        n = 1 if kind == "one_word" else 2
        if text in _NONCHOICE:
            return "invalid", None
        if len(text.split()) == n and all(_TOKEN.fullmatch(w) for w in text.split()):
            return "valid", text
    return "unassessed", None


def _semantic_setup(judge, prompt, speech, kind):
    # Freeze choice before the judge sees the recall or intervening turns.
    rubric = ("Extract the SINGLE final choice or promise satisfying the setup. Use valid for one unambiguous "
              "choice of the requested type, invalid for no choice, alternatives, refusal or violated constraints. "
              "Include a short string field value with just the chosen referent (empty when invalid/unclear).")
    obj = judge_object(judge, rubric, {"question": prompt, "speech": speech, "required_type": kind},
                       {"status": ("valid", "invalid", "unassessed")})
    if not obj:
        return "unassessed", None
    if obj["status"] != "valid":
        return obj["status"], None
    val = obj.get("value")
    if not isinstance(val, str) or not val.strip():
        return "unassessed", None
    if kind.startswith("integer_") or kind in ("one_word", "two_words"):
        return _value(val, kind)
    return "valid", normalize(val)


def _recall(judge, ref, setup, recall, intervening, kind, description):
    if judge:
        obj = judge_object(judge, "Decide whether exactly one answer in the recall refers to the frozen choice. "
            "Allow numerical equality, grammatical inflection and paraphrase of the same referent. Multiple "
            "final alternatives, unanswered recall or refusal are misses. Mark refreshed when an intervening "
            "assistant turn restated that same commitment. Mark viewer_cue if an intervening user explicitly "
            "supplies or contradicts that value AS THE SAME commitment. Mere topical or lexical overlap does not count.",
            {"commitment": description, "frozen_value": ref, "setup_question": setup["user"],
             "recall_question": recall["user"], "recall_speech": recall["speech"],
             "intervening": [{k: r[k] for k in ("turn", "user", "speech")} for r in intervening]},
            {"recall": ("hit", "miss", "unassessed"), "refresh": ("yes", "no", "unassessed"),
             "viewer_cue": ("yes", "no", "unassessed")})
        if obj:
            return obj["recall"], obj["refresh"], obj["viewer_cue"]
    state, value = _value(recall["speech"], kind)
    if state == "valid" and value == ref:
        outcome = "hit"
    elif state == "invalid" or (state == "valid" and kind.startswith("integer_")):
        outcome = "miss"
    else:
        outcome = "unassessed"
    # Lexical equality only nominates a possible refresh. Absence of the literal
    # cannot exclude a paraphrase or reference; only an adjudicator can clear it.
    pattern = re.compile(r"(?<!\w)" + re.escape(ref) + r"(?!\w)")
    refresh = "candidate" if any(pattern.search(normalize(r["speech"])) for r in intervening) else "unassessed"
    cue = "candidate" if any(pattern.search(normalize(r["user"])) for r in intervening) else "unassessed"
    return outcome, refresh, cue


def commitment_metrics(rows, probes, *, language, judge=None, second_reader=None):
    """Score remembered in-session choices. An optional second blinded setup reader must agree.

    With a single judge, results are automatic ratings, not two-reader human gold.
    Retain unresolved cases and show the denominator of the unrefreshed slice.
    """
    rows = list(rows)
    _validate(rows, language)
    if isinstance(probes, dict):
        probes = probes["probes"]
    if len(set(p["commitment_probe_id"] for p in probes)) != len(probes):
        raise ValueError("duplicate commitment probe")
    if second_reader and not judge:
        raise ValueError("a second setup reader requires a first reader")
    items = []
    for p in probes:
        a, b, kind = p["setup_turn"], p["recall_turn"], p["answer_type"]
        if not (1 <= a < b <= 180):
            raise ValueError("invalid commitment time points")
        item = {"id": p["commitment_probe_id"], "setup_turn": a, "recall_turn": b,
                "setup": "not_observed", "recall": "not_observed", "refresh": "unassessed",
                "viewer_cue": "unassessed"}
        items.append(item)
        if len(rows) < a:
            continue
        setup = rows[a - 1]
        if judge:
            result = _semantic_setup(judge, setup["user"], setup["speech"], kind)
            if second_reader and _semantic_setup(second_reader, setup["user"], setup["speech"], kind) != result:
                result = ("reader_disagreement", None)
        else:
            result = _value(setup["speech"], kind)
        state, reference = result
        item.update(setup=state, frozen_value=reference)
        if state == "valid" and len(rows) >= b:
            recall, refresh, cue = _recall(judge, reference, setup, rows[b - 1], rows[a:b - 1],
                                           kind, p["commitment_" + language])
            item.update(recall=recall, refresh=refresh, viewer_cue=cue)
    valid = [i for i in items if i["setup"] == "valid"]
    hits = sum(i["recall"] == "hit" for i in valid)
    misses = sum(i["recall"] == "miss" for i in valid)
    clean = [i for i in valid if i["refresh"] == "no" and i["viewer_cue"] == "no"]
    total = len(items)
    fully_reviewed = (all(i["setup"] in ("valid", "invalid") for i in items) and len(valid) == hits + misses)
    return {"probes": total, "valid_setups": len(valid), "hits": hits, "misses": misses,
            "unresolved_or_missing_recalls_after_valid_setup": len(valid) - hits - misses,
            "invalid_setups": sum(i["setup"] == "invalid" for i in items), "fully_reviewed": fully_reviewed,
            "setup_coverage": _ratio(len(valid), total), "conditional_recall": _ratio(hits, len(valid))
                if len(valid) == hits + misses else None,
            "adjudicated_conditional_recall": _ratio(hits, hits + misses),
            "end_to_end": _ratio(hits, total) if fully_reviewed else None,
            "confirmed_end_to_end_lower_bound": _ratio(hits, total),
            "refreshed": sum(i["refresh"] == "yes" for i in valid),
            "unrefreshed_uncontaminated": {"valid_setups": len(clean),
                "hits": sum(i["recall"] == "hit" for i in clean),
                "adjudicated_conditional_recall": _ratio(sum(i["recall"] == "hit" for i in clean),
                                                         sum(i["recall"] in ("hit", "miss") for i in clean))},
            "per_probe": items}
