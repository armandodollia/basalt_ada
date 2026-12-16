"""A single run: one request on the engine's request line."""
from __future__ import annotations

import math
import queue
import time

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied, EngineError
from serve.prompt import PromptText
from serve.engine.process_control import PP_CHUNK_MAX, PP_FLOOR_TOK_S, PP_SLACK, _WAKE, _attach_wake
from serve.engine.process_lines import request_err


class EngineSolo:
    """ProcessEngine's single-request generation."""

    def _score_choices(self, ids, choices, cancel):
        """Read the final prompt row for the listed tokens, including tokens outside the model's top picks."""
        scores = None
        for item in self.generate(ids, 1, {}, cancel, score_choices=choices):
            if isinstance(item, list):
                scores = item
        if cancel.is_set():
            return []
        if scores is None or len(scores) != len(choices) or not all(math.isfinite(x) for x in scores):
            raise EngineError("the engine did not return a finite score for every candidate token")
        return scores

    def score_paths(self, ids, points, cancel):
        """Return candidate logits and engine timing for one group of branches with the same prompt: packed in the
        engine's branch sessions when it says `decision_context=N` and they fit, else one scored prompt per point."""
        timing = {"prompt_ms": 0, "windows": 0}
        context = int(self.info.get("decision_context") or 0)
        if len(ids) + max(len(suffix) for suffix, _ in points) <= context:
            rows = [row for row in self.generate(ids, 1, {}, cancel, score_paths=points) if isinstance(row, list)]
            if cancel.is_set():
                return [], {}
            if rows == [[]]:
                timing.update(prompt_ms=self.last["prompt_ms"], reused=self.last.get("reused", 0))
            else:
                if len(rows) != len(points) or any(
                    len(row) != len(choices) or not all(math.isfinite(value) for value in row)
                    for row, (_, choices) in zip(rows, points)
                ):
                    raise EngineError("the engine did not return a finite score for every candidate token")
                return rows, self.last

        rows = []
        for suffix, choices in points:
            if cancel.is_set():
                break
            rows.append(self._score_choices(ids + list(suffix), choices, cancel))
            last = self.last or {}
            timing.setdefault("reused", last.get("reused", 0))
            timing["prompt_ms"] += last.get("prompt_ms", 0)
            timing["windows"] += last.get("windows", 1)
        return rows, timing

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False, score_choices=(), score_paths=()):
        """Yield token ids, and None as a 10 s heartbeat while the engine is quiet. An early-leaving consumer or
        `cancel` makes the engine STOP. `stop_soon` (an Event), once set, makes it STOP too, but the tokens of the
        windows already under way still come and the generator ends at the DONE: the engine holds exactly the prompt
        and every token yielded but the last, so a next request that extends them reads only its new tokens."""
        fallback = getattr(embeddings, "legacy_path", None)
        if fallback is None:
            yield from self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session,
                                           score_choices, score_paths)
            return
        emitted = False
        try:
            for token in self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session):
                emitted |= token is not None
                yield token
        except EngineError as e:
            if emitted or str(e) != "media cache miss":
                raise
            if not cancel.is_set():
                yield from self._generate_once(ids, max_new, sampling, cancel, fallback(), session, stop_soon, pin_session)

    def _generate_once(self, ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session,
                       score_choices=(), score_paths=()):
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        text = ids if isinstance(ids, PromptText) else None
        if text is not None and (embeddings or not self.info.get("text_prompt")):
            ids, max_new = text.resolve(int(max_new), self.max_context)    # this engine takes ids
            text = None
        if getattr(self, "batch", 0) and not (score_choices or score_paths):   # scoring rows run plain (solo_turn)
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings, session, stop_soon,
                                             pin_session=pin_session)
            return
        self.progress = None
        self._reset_read()
        self.prefill_tok_s_mean = None
        if text is not None:
            body = text.text
            clip = " clip=1" if text.clip else ""
            payload = (f"GENT {int(max_new)}{self.sampling_keys(sampling or {})}{clip} "
                       f"{len(body.encode('utf-8'))}{text.header_words()}\n{body}")
        else:
            head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
                f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
            if score_choices:
                head += " score_choices=" + ",".join(map(str, score_choices))
            if score_paths:
                head += " score_paths=" + ";".join(",".join(map(str, suffix)) + ":" + ",".join(map(str, choices))
                                                   for suffix, choices in score_paths)
            payload = f"{head} {','.join(str(int(t)) for t in ids)}\n"
        proc, wlock = self.proc, self._wlock()
        try:
            with wlock:
                proc.stdin.write(payload)
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):    # the pipe is gone: the engine died
            raise self._died() from None
        done = False
        # silence allowance: silence_s plus the first chunk's read time; each PP line resets it to its chunk's time
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        soft_sent = False
        lp = None                                         # the P line of the next T line (logprobs)
        detach_cancel = _attach_wake(cancel, self.lines)
        detach_stop = _attach_wake(stop_soon, self.lines)
        try:
            while True:
                if not soft_sent and stop_soon is not None and stop_soon.is_set():
                    if not self.can_stop:
                        return                            # an engine that cannot stop early: STOP and drain below
                    try:
                        with wlock:
                            proc.stdin.write("STOP\n")
                            proc.stdin.flush()
                    except (OSError, ValueError, AttributeError):
                        pass
                    soft_sent = True
                if cancel.is_set():
                    return
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # nothing is listening: no STOP, no drain
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = self.lines.get(timeout=min(wait, 0.5))     # polls plain Event; WakeEvent wakes at once
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # 10 s heartbeat
                    continue
                if line is _WAKE:
                    continue
                if line is None:
                    done = True
                    raise self._died()
                heard = time.monotonic()                  # any line counts as output
                beat = heard
                if (score_choices or score_paths) and line.startswith("SCORE "):
                    yield [float(value) for value in line.split()[1:]]
                    continue
                if score_paths and line.rstrip() == "SCORE_UNAVAILABLE":
                    yield []
                    continue
                if line.startswith("P "):
                    lp = logprob_line(line.split()[1:])
                    continue
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield logprob_token(int(line[2:]), lp)
                    lp = None
                elif line.startswith("PT ") and text is not None:   # the engine tokenized the text
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].lstrip("-").isdigit():
                        text.set_counted(int(f[1]), int(f[2]))
                        allow = silence + min(int(f[1]), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
                    yield None
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self._note_read(f)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():
                        return
                    yield None                            # PP lines reset the 10 s wait, so heartbeat here
                elif line.startswith("PL "):              # live progress inside a chunk: only the display moves
                    self._note_live(line)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):          # reused tokens: the first chunk starts after them
                    self._note_resume(line)
                    try:
                        read_to = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    err = line[4:].strip()
                    raise request_err(err, text.explain(err) if text is not None else None)
        finally:
            detach_cancel()
            detach_stop()
            if not done:                                  # consumer left early: STOP and drain to DONE
                if self.can_stop:
                    try:
                        with wlock:
                            proc.stdin.write("STOP\n")
                            proc.stdin.flush()
                    except (OSError, ValueError, AttributeError):
                        pass
                # never wait untimed: this holds the request FIFO. With STOP the whole drain gets the current
                # allowance; without it the engine runs to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if left is not None and left <= 0:
                            raise queue.Empty
                        line = self.lines.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is _WAKE:
                        continue
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()
