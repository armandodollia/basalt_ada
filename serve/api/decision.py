"""Jev-style finite decisions over the model's allowed next-token branches."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from os.path import commonprefix

from serve.engine.errors import ClientGone

MAX_CHOICES = 255
MAX_CONTEXTS = 256
MAX_FIELDS = 32
DEFAULT_TREE_MAX = 128
PROMPT = (
    "Select the requested field value from its allowed values, based on the context. "
    "Respond with the JSON value only.\n\nFields:\n"
)


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def number(value) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("expected a finite number")
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError("expected a finite number")
    return value


def numeric_choices(spec: dict, kind: str, json_schema: bool):
    low = number(spec.get("minimum"))
    high = number(spec.get("maximum"))
    if kind == "integer":
        if not all(isinstance(spec[k], int) for k in ("minimum", "maximum")):
            raise ValueError("integer bounds must be integers")
        step = Decimal(1)
    else:
        step = number(spec.get("multipleOf" if json_schema else "step"))
    if step <= 0 or low > high:
        raise ValueError("numeric bounds must be ordered with a positive step")
    try:
        count = (high - low) / step
    except InvalidOperation as error:
        raise ValueError("invalid numeric grid") from error
    if count != count.to_integral_value() or count >= MAX_CHOICES:
        raise ValueError(f"the grid must include both ends and hold 1-{MAX_CHOICES} values")
    grid = [low + i * step for i in range(int(count) + 1)]
    if kind == "integer":
        return [int(v) for v in grid], [format(v, "f") for v in grid]
    places = max(0, *(-v.as_tuple().exponent for v in (low, high, step)))
    return [float(v) for v in grid], [format(v, f".{places}f") for v in grid]


@dataclass(frozen=True)
class Field:
    name: str
    description: str
    values: list
    encoded: list[str]
    aggregate: str
    numeric: bool

    @classmethod
    def from_spec(cls, name, spec, json_schema):
        if not isinstance(spec, dict):
            raise ValueError(f"field {name!r} must be an object")
        description = spec.get("description", "")
        if not isinstance(description, str) or (not description and not json_schema):
            raise ValueError(f"field {name!r} needs a description")
        kind = "enum" if "enum" in spec else spec.get("type")
        numeric = kind in ("integer", "number")
        if numeric:
            values, encoded = numeric_choices(spec, kind, json_schema)
        elif kind == "boolean":
            values, encoded = [True, False], ["true", "false"]
        elif kind in ("enum", "choice", "selection"):
            values = spec.get("enum", spec.get("choices"))
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"field {name!r} needs a list of string choices")
            encoded = [json_text(v) for v in values]
        else:
            raise ValueError(f"field {name!r} requires enum, boolean, integer, or number")
        if not 1 <= len(encoded) <= MAX_CHOICES or len(set(encoded)) != len(encoded):
            raise ValueError(f"field {name!r} needs 1-{MAX_CHOICES} distinct choices")
        aggregate = spec.get("aggregate", spec.get("x-aggregate", "mode"))
        if aggregate != "mode" and not (numeric and aggregate in ("mean", "median")):
            raise ValueError(f"field {name!r} has an invalid aggregate")
        return cls(name, description, values, encoded, aggregate, numeric)

    def catalog(self):
        description = ": " + self.description if self.description else ""
        return f"{json_text(self.name)}{description}\nAllowed values: " + ", ".join(self.encoded)

    def make_tree(self, tokenizer):
        suffix = f"  {json_text(self.name)}: "
        paths = [tokenizer.encode(suffix + value + "\n", parse_special=False) for value in self.encoded]
        common = commonprefix(paths)
        prefix = common[:min(len(path) - 1 for path in paths)]
        root = {}
        for index, path in enumerate(paths):
            node = root
            for token in path[len(prefix):-1]:
                child = node.setdefault(token, {})
                if not isinstance(child, dict):
                    raise ValueError(f"field {self.name!r} has colliding token paths")
                node = child
            if path[-1] in node:
                raise ValueError(f"field {self.name!r} has colliding token paths")
            node[path[-1]] = index
        return prefix, root

    def result(self, distribution, scored_nodes, tree):
        winner = max(distribution, key=lambda index: (distribution[index], -index))
        interval = None
        if self.numeric and tree:
            ordered = sorted(distribution, key=self.values.__getitem__)

            def quantile(q):
                mass = 0.0
                for index in ordered:
                    mass += distribution[index]
                    if mass >= q:
                        return index
                return ordered[-1]

            if self.aggregate == "median":
                winner = quantile(0.5)
            elif self.aggregate == "mean":
                mean = math.fsum(self.values[i] * distribution[i] for i in ordered)
                winner = min(ordered, key=lambda i: abs(self.values[i] - mean))
            interval = [self.values[quantile(q)] for q in (0.1, 0.9)]
        result = {"value": self.values[winner], "probability": distribution[winner],
                  "scored_nodes": scored_nodes, "tree": tree}
        if interval is not None:
            result["interval_p10_p90"] = interval
        return result


def request_parts(req):
    contexts = req.get("contexts")
    if not isinstance(contexts, list) or not 1 <= len(contexts) <= MAX_CONTEXTS or not all(
        isinstance(context, str) and context for context in contexts
    ):
        raise ValueError(f"contexts must contain 1-{MAX_CONTEXTS} non-empty strings")
    schema = req.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("schema must be an object")
    json_schema = "properties" in schema
    props = schema.get("properties") if json_schema else schema
    if not isinstance(props, dict) or not 1 <= len(props) <= MAX_FIELDS:
        raise ValueError(f"schema must define 1-{MAX_FIELDS} fields")
    fields = [Field.from_spec(name, spec, json_schema) for name, spec in props.items()]
    instructions = req.get("instructions", "")
    if not isinstance(instructions, str):
        raise ValueError("instructions must be a string")
    mode = req.get("mode", "auto")
    if mode not in ("auto", "tree", "greedy"):
        raise ValueError("mode must be auto, tree, or greedy")
    tree_max = req.get("tree_max", DEFAULT_TREE_MAX)
    if type(tree_max) is not int or not 1 <= tree_max <= MAX_CHOICES:
        raise ValueError(f"tree_max must be an integer from 1 to {MAX_CHOICES}")
    if req.get("cache_prompt", True) is not True:
        raise ValueError("cache_prompt must be true for the Basalt decision scorer")
    system = PROMPT + "\n".join(field.catalog() for field in fields) + "\n" + instructions
    return fields, contexts, system, mode, tree_max


def allowed_probabilities(scores):
    maximum = max(scores)
    weights = [math.exp(score - maximum) for score in scores]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def decision_points(root):
    pending = [(root, ())]
    while pending:
        node, suffix = pending.pop()
        if isinstance(node, int):
            continue
        if len(node) > 1:
            yield suffix, list(node)
        for token, child in node.items():
            pending.append((child, suffix + (token,)))


def score_tree(root, prompt, score, use_tree):
    cached = {}
    if use_tree:
        points = list(decision_points(root))
        if points:
            cached = {suffix: row for (suffix, _), row in zip(points, score(prompt, points))}
    pending = [(root, (), 1.0)]
    probabilities = {}
    scored_nodes = 0
    while pending:
        node, prefix, mass = pending.pop()
        if isinstance(node, int):
            probabilities[node] = mass
            continue
        tokens = list(node)
        if len(tokens) == 1:
            token = tokens[0]
            pending.append((node[token], prefix + (token,), mass))
            continue
        scores = cached[prefix] if use_tree else score(prompt, [(prefix, tokens)])[0]
        branch = allowed_probabilities(scores)
        scored_nodes += 1
        if use_tree:
            for token, probability in zip(tokens, branch):
                pending.append((node[token], prefix + (token,), mass * probability))
        else:
            winner = max(range(len(tokens)), key=branch.__getitem__)
            token = tokens[winner]
            pending.append((node[token], prefix + (token,), mass * branch[winner]))
    if use_tree:
        total = math.fsum(probabilities.values())
        probabilities = {index: probability / total for index, probability in probabilities.items()}
    return probabilities, scored_nodes


def decide(service, parts, score, cancel):
    started = time.monotonic()
    fields, contexts, system, mode, tree_max = parts
    tokenizer = service.tok
    trees = [field.make_tree(tokenizer) for field in fields]
    output_start = tokenizer.encode("{\n", parse_special=False)

    def render(context):
        return service.encode_prompt([{"role": "system", "content": system}, {"role": "user", "content": context}],
                                     None, {"enable_thinking": False})

    starts = [render(context) + output_start for context in contexts]
    shared = len(commonprefix([render(""), *starts]))
    results = []
    cached_tokens = 0
    prefill_ms = 0.0
    rounds = 0
    started_scoring = False

    def logits(prompt, points):
        nonlocal cached_tokens, prefill_ms, rounds, started_scoring
        if cancel.is_set():
            raise ClientGone
        values, timing = score(prompt, points, cancel)
        if cancel.is_set():
            raise ClientGone
        prefill_ms += timing.get("prompt_ms", 0)
        rounds += timing.get("windows", 0)
        if not started_scoring:
            cached_tokens = min(timing.get("reused", 0), shared)
            started_scoring = True
        return values

    for prompt in starts:
        answers = {}
        rows = 0
        for field, (prefix, root) in zip(fields, trees):
            tree = mode == "tree" or (mode == "auto" and len(field.values) <= tree_max)
            dist, nodes = score_tree(root, prompt + prefix, logits, tree)
            answers[field.name] = field.result(dist, nodes, tree)
            rows += nodes
        results.append({
            "decision": {name: answer["value"] for name, answer in answers.items()},
            "fields": answers,
            "usage": {"context_tokens": len(prompt) - shared, "scored_rows": rows},
        })
    totals = {key: sum(result["usage"][key] for result in results) for key in ("context_tokens", "scored_rows")}
    elapsed_ms = (time.monotonic() - started) * 1000
    return {
        "object": "decision", "model": service.model, "created": int(time.time()), "results": results,
        "usage": {"prompt_tokens": shared + totals["context_tokens"], "cached_tokens": cached_tokens, **totals},
        "timings": {"prefill_ms": prefill_ms, "scoring_ms": max(0.0, elapsed_ms - prefill_ms),
                    "total_ms": elapsed_ms, "rounds": rounds, "per_decision_ms": elapsed_ms / len(results)},
    }
