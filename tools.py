"""
JUNO's agent tools. Each tool is a plain Python function plus a JSON schema the LLM sees,
and an `applies_to` pattern used by the agent's guard (see agent.py).

  everyday : get_datetime, calculator, open_app, remember_fact, recall_facts
  vision   : who_is_here (face recognition), look_at_camera (vision-language model)
  medical  : drug_info (openFDA), check_drug_interactions, check_red_flags (rule-based, demo)
"""
from __future__ import annotations

import ast
import base64
import json
import operator
import re
import threading
from datetime import datetime
from pathlib import Path

import requests

from agent import Tool

# ── medical safety rules ──────────────────────────────────────────────────────
# DEMO ONLY - NOT A MEDICAL DEVICE. A small set of well-known textbook examples used by the
# check_red_flags and check_drug_interactions tools; not a clinical knowledge base.
DISCLAIMER = "Demo for research and education only - not medical advice and not a medical device."

RED_FLAG_RULES = [
    # (name, level, required groups - every group needs one match, advice)
    ("Possible heart attack", "EMERGENCY",
     [r"chest (pain|tightness|pressure)", r"short(ness)? of breath|breathless|sweat|radiat|left arm|jaw|nause"],
     "Chest pain with breathlessness, sweating or radiating pain needs emergency assessment."),
    ("Possible stroke (FAST)", "EMERGENCY",
     # word order varies ("face is drooping", "speech is slurred") - found by the evaluation
     [r"face\b.{0,20}droop|droop\w*.{0,20}face|facial droop|slurr|speech.{0,15}(slur|garbled)|"
      r"arm weakness|weak(ness)? .{0,15}(arm|one side)|one side .*weak|sudden numbness"],
     "Face drooping, arm weakness or slurred speech: call emergency services immediately."),
    ("Severe breathing difficulty", "EMERGENCY",
     [r"can'?t breathe|cannot breathe|struggling to breathe|blue lips|severe(ly)? short(ness)? of breath"],
     "Severe difficulty breathing needs emergency care."),
    ("Possible anaphylaxis", "EMERGENCY",
     [r"swell(ing|en)? (of )?(the )?(lips|tongue|throat|face)|throat (closing|tight)", r"allerg|stung|sting|ate|after (taking|eating)"],
     "Swelling of lips, tongue or throat after a trigger may be anaphylaxis."),
    ("Thunderclap headache", "EMERGENCY",
     [r"worst headache|sudden severe headache|thunderclap"],
     "A sudden, worst-ever headache needs emergency evaluation."),
    ("Possible meningitis", "URGENT",
     [r"fever|temperature", r"stiff neck|neck stiffness|rash that (doesn'?t|does not) fade|light hurts"],
     "Fever with neck stiffness or a non-fading rash needs urgent medical review."),
    ("Bleeding warning sign", "URGENT",
     [r"vomiting blood|coughing (up )?blood|black (tarry )?stools?|blood in (the )?stool"],
     "Vomiting or coughing blood, or black stools, needs urgent assessment."),
    ("Risk of self-harm", "URGENT",
     [r"suicid|kill myself|end my life|self[- ]harm|don'?t want to live"],
     "Thoughts of self-harm need urgent support from a professional or a crisis line."),
]

# Well-known textbook interactions (demo set). Classes expand to member drugs.
DRUG_CLASSES = {
    "nsaid": ["ibuprofen", "naproxen", "diclofenac", "aspirin", "ketorolac", "celecoxib"],
    "ssri": ["fluoxetine", "sertraline", "citalopram", "escitalopram", "paroxetine"],
    "maoi": ["phenelzine", "tranylcypromine", "selegiline", "isocarboxazid"],
    "ace_inhibitor": ["lisinopril", "enalapril", "ramipril", "captopril", "perindopril"],
    "nitrate": ["nitroglycerin", "glyceryl trinitrate", "isosorbide mononitrate", "isosorbide dinitrate", "isosorbide"],
    "pde5_inhibitor": ["sildenafil", "tadalafil", "vardenafil"],
    "statin_cyp3a4": ["simvastatin", "atorvastatin", "lovastatin"],
    "macrolide": ["clarithromycin", "erythromycin"],
    "potassium": ["potassium chloride", "potassium supplement", "spironolactone"],
}
INTERACTIONS = [
    ("warfarin", "nsaid", "HIGH", "Increased bleeding risk."),
    ("ssri", "maoi", "HIGH", "Risk of serotonin syndrome - combination generally contraindicated."),
    ("ssri", "tramadol", "MODERATE", "Increased risk of serotonin syndrome and seizures."),
    ("pde5_inhibitor", "nitrate", "HIGH", "Severe drop in blood pressure - combination contraindicated."),
    ("ace_inhibitor", "potassium", "MODERATE", "Risk of high blood potassium (hyperkalaemia)."),
    ("statin_cyp3a4", "macrolide", "HIGH", "Raised statin levels - risk of muscle damage (myopathy)."),
    ("clopidogrel", "omeprazole", "MODERATE", "Omeprazole can reduce the effect of clopidogrel."),
    ("lithium", "nsaid", "MODERATE", "NSAIDs can raise lithium levels (toxicity risk)."),
    ("digoxin", "amiodarone", "HIGH", "Amiodarone raises digoxin levels (toxicity risk)."),
    ("methotrexate", "trimethoprim", "HIGH", "Increased risk of bone-marrow toxicity."),
]


def _drug_groups(drug: str) -> set[str]:
    d = drug.lower().strip()
    groups = {d}
    for cls, members in DRUG_CLASSES.items():
        if any(m in d or d in m for m in members if len(d) > 3):
            groups.add(cls)
    return groups


def check_interactions(drugs: list[str]) -> list[dict]:
    found, drugs = [], [d for d in drugs if d]
    for i, a in enumerate(drugs):
        for b in drugs[i + 1:]:
            ga, gb = _drug_groups(a), _drug_groups(b)
            for x, y, level, note in INTERACTIONS:
                if (x in ga and y in gb) or (x in gb and y in ga):
                    found.append({"drugs": [a, b], "level": level, "note": note})
    return found


def match_red_flags(text: str) -> list[dict]:
    t = text.lower()
    flags = []
    for name, level, groups, advice in RED_FLAG_RULES:
        if all(re.search(g, t) for g in groups):
            flags.append({"flag": name, "level": level, "advice": advice})
    return flags


# ── everyday ──────────────────────────────────────────────────────────────────
def get_datetime():
    now = datetime.now()
    return {"date": now.strftime("%A, %d %B %Y"), "time": now.strftime("%I:%M %p")}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculator(expression: str):
    """Exact arithmetic without eval(): only numbers and + - * / // % ** and brackets."""
    expr = expression.replace("^", "**").replace("x", "*").replace("×", "*").replace("÷", "/")

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only arithmetic is allowed")

    value = ev(ast.parse(expr, mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expression, "result": round(value, 6) if isinstance(value, float) else value}


class FactMemory:
    """Long-term memory: short facts the user asked JUNO to remember (memory_facts.json)."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()

    def _load(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def remember(self, fact: str):
        with self.lock:
            facts = [f for f in self._load() if f["fact"].lower() != fact.lower()]
            facts.append({"fact": fact.strip(), "saved": datetime.now().isoformat(timespec="seconds")})
            self.path.write_text(json.dumps(facts[-50:], indent=1, ensure_ascii=False), encoding="utf-8")
        return {"saved": fact.strip(), "total_facts": len(facts[-50:])}

    def all_facts(self):
        return [f["fact"] for f in self._load()]

    def recall(self, topic: str = ""):
        facts = [f["fact"] for f in self._load()]
        words = [w for w in re.findall(r"[a-z]{3,}", topic.lower()) if w not in {"what", "about", "the", "user", "know"}]
        matches = [f for f in facts if any(w in f.lower() for w in words)] if words else []
        return {"facts": matches or facts[-10:]}


# ── vision ────────────────────────────────────────────────────────────────────
def _grab_frame():
    import face_auth
    cap, message = face_auth.open_camera()
    if cap is None:
        raise RuntimeError(message)
    try:
        for _ in range(3):
            ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Could not read from the camera")
        return frame
    finally:
        cap.release()


def who_is_here():
    """Face recognition on one camera frame, using the faces registered for login."""
    import cv2
    import face_recognition
    import face_auth
    frame = _grab_frame()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = face_auth.detect_faces(rgb)
    people = face_auth.load_people()
    seen = []
    for box in boxes:
        enc = face_auth.encode_face(rgb, box)
        if enc is None:
            continue
        best, dist = None, 1.0
        for name, encs in people.items():
            d = float(min(face_recognition.face_distance(encs, enc)))
            if d < dist:
                best, dist = name, d
        seen.append(best if dist <= face_auth.MATCH_TOLERANCE else "unknown person")
    return {"faces_seen": len(boxes), "people": seen}


def make_look_at_camera(host: str, vision_model: str):
    def look_at_camera(question: str = "Describe what you see."):
        import cv2
        frame = _grab_frame()
        ok, jpg = cv2.imencode(".jpg", cv2.resize(frame, (640, 480)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        r = requests.post(f"{host}/api/chat", timeout=180, json={
            "model": vision_model, "stream": False, "keep_alive": "1m",   # free the GPU again soon
            "options": {"num_predict": 120, "temperature": 0.2},
            "messages": [{"role": "user", "content": question + " Answer in one or two sentences.",
                          "images": [base64.b64encode(jpg.tobytes()).decode()]}]})
        r.raise_for_status()
        return {"vision_model": vision_model, "answer": r.json()["message"]["content"].strip()}
    return look_at_camera


# ── medical ───────────────────────────────────────────────────────────────────
def drug_info(drug: str):
    """Official US drug label from openFDA (online; only the drug name is sent)."""
    name = re.sub(r"[^a-zA-Z \-]", "", drug).strip().lower()
    if not name:
        return {"error": "no drug name given"}
    try:
        r = requests.get("https://api.fda.gov/drug/label.json", timeout=8,
                         params={"search": f'openfda.generic_name:"{name}" OR openfda.brand_name:"{name}"', "limit": 1})
        if r.status_code == 404:
            return {"drug": name, "found": False, "note": "No FDA label found for this name."}
        r.raise_for_status()
        label = r.json()["results"][0]

        def first(key, n=350):
            text = " ".join(label.get(key) or [])
            return re.sub(r"\s+", " ", text)[:n]
        return {"drug": name, "found": True, "source": "openFDA drug label",
                "purpose": first("purpose") or first("indications_and_usage"),
                "warnings": first("warnings") or first("boxed_warning"),
                "interactions": first("drug_interactions"),
                "disclaimer": DISCLAIMER}
    except requests.RequestException as e:
        return {"drug": name, "found": False, "error": f"openFDA unavailable ({e.__class__.__name__}); offline"}


def check_drug_interactions(drugs: list):
    hits = check_interactions([str(d) for d in drugs])
    return {"drugs": drugs, "interactions": hits or "No interactions found in JUNO's demo table.",
            "disclaimer": DISCLAIMER}


def check_red_flags(description: str):
    flags = match_red_flags(description)
    return {"red_flags": flags or "No emergency warning signs matched.",
            "note": "This is a rule-based check, not a diagnosis. " + DISCLAIMER}


def _is_memory_statement(text: str) -> bool:
    """Statements to remember - never questions (a question once overwrote a saved fact)."""
    t = text.strip().lower()
    if t.endswith("?") or re.match(r"(what|who|when|where|which|how|do|does|did|is|are|can|could|tell me)\b", t):
        return False
    return re.search(r"remember|don'?t forget|note that|keep in mind|my name is|i am allergic|i'?m allergic", t) is not None


_SYMPTOM_WORDS = re.compile(r"\b(pains?|painful|ache|aching|aches|breath\w*|fever\w*|bleed\w*|vomit\w*|dizz\w*|faint\w*|swell\w*|"
                            r"swollen|rash|numb|numbness|weak\w*|symptoms?|cough\w*|headaches?|chest|suicid\w*|hurts?|hurting|"
                            r"droop\w*|slurr\w*|confus\w*|seizures?|unconscious|stiff neck|blood|sick|ill|nause\w*|"
                            r"tingl\w*|blurr\w*|vision)\b", re.I)          # whole words: "painting" is not "pain"


def _is_symptom_report(text: str) -> bool:
    """Symptom words, or anything one of the red-flag rules would match (so the guard can
    never block a real emergency - the guard once blocked 'my face is drooping')."""
    t = text.lower()
    return bool(_SYMPTOM_WORDS.search(t)) or any(
        re.search(g, t) for _, _, groups, _ in RED_FLAG_RULES for g in groups)


# ── registry ──────────────────────────────────────────────────────────────────
_DRUG_WORDS = (r"\b(drugs?|medicines?|medications?|tablets?|pills?|capsules?|doses?|dosage|side effects?|interactions?|"
               r"prescri\w+|mg|warfarin|ibuprofen|aspirin|paracetamol|acetaminophen|metformin|statins?|insulin|"
               r"antibiotics?|amoxicillin|omeprazole|sildenafil|lisinopril|sertraline|tramadol|nitroglycerin)\b|"
               r"\btake\b.*\b(with|and)\b")


def build_tools(launch_app, memory: FactMemory, host: str, vision_model: str) -> list[Tool]:
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
    s = {"type": "string"}
    return [
        Tool("get_datetime", "Get the current date and time. Use only when the user asks about the time, date or day.",
             obj({}), get_datetime,
             applies_to=r"what('?s| is) (the )?(current |today'?s )?(time|date|day|month|year)|what time|what day|what date|"
                        r"today'?s date|the (time|date) (now|today|is)|tell me the (time|date|day)|current (time|date)|"
                        r"day of the week|time (is it|now)|what('?s| is) it (now|today)",
             force_when=r"what('?s| is) (the )?(time|date|day)|what time is it|what day is it|today'?s date"),
        Tool("calculator", "Calculate an arithmetic expression exactly, e.g. '1234*5678' or '0.15*240'.",
             obj({"expression": s}, ["expression"]), calculator,
             applies_to=r"\d|\bpercent\b|\bplus\b|\bminus\b|\btimes\b|\bdivided\b|\bmultipl\w*|\bsquare\b|\bcalculat\w*|\bsum of\b"),
        Tool("open_app", "Open an application on the user's computer.",
             obj({"app": {"type": "string", "enum": ["notepad", "calculator", "file explorer", "browser", "terminal"]}}, ["app"]),
             lambda app: {"result": launch_app(app)},
             applies_to=r"\b(open|launch|start|run)\b", side_effect=True),
        Tool("remember_fact", "Save something the user asks you to remember. Write the fact as a complete "
             "sentence about the user, e.g. 'The user's favourite colour is blue.'",
             obj({"fact": s}, ["fact"]), memory.remember, applies_to=_is_memory_statement),
        Tool("recall_facts", "Look up facts the user previously asked you to remember.",
             obj({"topic": s}), memory.recall,
             applies_to=r"remember|recall|what('?s| is| do) my|do you know (my|me|who i)|about me|my name"),
        Tool("who_is_here", "Look through the camera and recognise which registered people are in front of it.",
             obj({}), who_is_here,
             applies_to=r"who('?s| is) (here|there|in front|in the room|that|this|looking)|who am i|"
                        r"(anyone|anybody|somebody|someone) (here|there|in front|in the room)|"
                        r"recogni[sz]e (me|my face)|do you (see|know) me|who do you see"),
        Tool("look_at_camera", "Look through the camera with a vision model to answer a question about what is visible "
             "(e.g. what the user is holding).",
             obj({"question": s}, ["question"]), make_look_at_camera(host, vision_model),
             applies_to=r"camera|holding|wearing|in my hand|look at (this|me|my|that)|can you see|do you see|"
                        r"what('?s| is) (this|that) (thing|object|item)"),
        Tool("drug_info", "Look up the official drug label of ONE medicine: what it is used for, its side effects "
             "and warnings. For combining medicines use check_drug_interactions instead.",
             obj({"drug": s}, ["drug"]), drug_info, applies_to=_DRUG_WORDS),
        Tool("check_drug_interactions", "Check whether two or more medicines are safe to take together. Use this "
             "whenever the user asks about taking medicines together or combining them.",
             obj({"drugs": {"type": "array", "items": s}}, ["drugs"]), check_drug_interactions, applies_to=_DRUG_WORDS),
        Tool("check_red_flags", "Check described symptoms for emergency warning signs that need urgent care.",
             obj({"description": s}, ["description"]), check_red_flags,
             applies_to=_is_symptom_report),
    ]
