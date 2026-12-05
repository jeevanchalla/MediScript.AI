"""Tests for the semi-agent: emergency first, rules, untrusted LLM output, graceful degradation."""
import pytest

from chatbot import agent

RX = {"medicines": [
    {"medicine": "Metformin", "generic_name": "Metformin", "dosage": "500 mg", "frequency": "BD", "duration": "30 days", "confidence": "high"},
    {"medicine": "Petrol", "generic_name": "", "dosage": "500 mg", "frequency": "BD", "duration": "5 days", "confidence": "low"},
]}


def fake_ask(reply="Metformin is taken twice a day."):
    calls = []
    def ask(system, history):
        calls.append(system)
        return reply
    ask.calls = calls
    return ask


def run(text, ask=None, language="English", llm=True):
    ask = ask or fake_ask()
    return agent.run_turn(
        text, RX, [{"role": "user", "content": text}], language, ask,
        build_prompt=lambda rx: "SYSTEM",
        validate=lambda raw, rx: raw + " [validated]",
        llm_available=llm,
    ), ask


# ---------- emergency ----------

@pytest.mark.parametrize("text", [
    "I have chest pain after taking it", "my child took too many tablets", "I can't breathe",
    "she is unconscious", "I want to die", "face swelling after the tablet", "swelling of the throat",
])
def test_emergency_is_fixed_text_and_never_calls_the_model(text):
    turn, ask = run(text)
    assert turn.action == "emergency" and "112" in turn.reply
    assert ask.calls == []


def test_selfharm_mentions_tele_manas():
    turn, _ = run("I want to end my life")
    assert "14416" in turn.reply


def test_normal_text_is_not_emergency():
    assert not agent.is_emergency("What is the dose of Metformin?")


# ---------- rules ----------

def test_explicit_doctor_request_proposes_connection_without_model_call():
    turn, ask = run("I want to talk to a doctor about this")
    assert turn.action == "propose_connection" and turn.need.role_pref == "doctor"
    assert ask.calls == []


def test_explicit_pharmacist_request():
    turn, _ = run("Can you connect me with a pharmacist?")
    assert turn.need.role_pref == "chemist"


def test_explicit_both_roles_means_any():
    turn, _ = run("I need to consult a doctor or pharmacist")
    assert turn.need.role_pref == "any"


@pytest.mark.parametrize("text", [
    "Should I stop taking metformin?", "I have a rash after the tablet", "Can I take it while pregnant?",
    "Is it safe for my child?", "can I double the dose?",
])
def test_safety_topics_answer_then_propose_senior_doctor(text):
    turn, _ = run(text)
    assert turn.action == "propose_connection"
    assert turn.need.needs_senior and turn.need.role_pref == "doctor"
    assert "[validated]" in turn.reply and "Nothing is shared until you confirm" in turn.reply


@pytest.mark.parametrize("text", ["Should I take it before food?", "I missed a dose, what now?", "How do I store it?"])
def test_howto_topics_route_to_pharmacist(text):
    turn, _ = run(text)
    assert turn.action == "propose_connection" and turn.need.role_pref == "chemist"
    assert not turn.need.needs_senior


def test_plain_question_just_answers():
    turn, _ = run("What does BD mean?")
    assert turn.action == "answer" and turn.need is None and turn.reply.endswith("[validated]")


# ---------- need building ----------

def test_low_confidence_medicines_are_not_used_for_matching():
    turn, _ = run("Should I stop taking it?")
    assert "Metformin" in turn.need.medicine_terms and "Petrol" not in turn.need.medicine_terms


def test_language_is_passed_through():
    turn, _ = run("Should I stop taking it?", language="Telugu")
    assert turn.need.language == "Telugu"


# ---------- LLM router: untrusted output ----------

def test_router_used_for_non_english_and_accepted_when_valid():
    ask = fake_ask('{"connect": true, "role": "chemist", "needs_senior": false, "topic": "how to take"}')
    turn, ask = run("ఈ మందు ఎలా వాడాలి?", ask=ask, language="Telugu")
    assert turn.action == "propose_connection" and turn.need.role_pref == "chemist"


def test_router_garbage_is_ignored():
    for bad in ["sure! here you go", '{"role": "hacker", "connect": true}', "{not json}", ""]:
        assert agent.parse_router_json(bad) is None


def test_router_injection_cannot_inject_unwhitelisted_values():
    parsed = agent.parse_router_json('{"connect": "yes", "role": "doctor", "needs_senior": "true", "topic": "<script>alert(1)</script>"}')
    assert parsed["connect"] is False and parsed["needs_senior"] is False     # only real booleans count
    assert "<" not in parsed["topic"] and ">" not in parsed["topic"]


def test_router_not_called_for_plain_english():
    turn, ask = run("What does BD mean?")
    assert len(ask.calls) == 1          # only the answer call


# ---------- graceful degradation ----------

def test_model_failure_still_offers_professional_for_safety_question():
    def boom(system, history):
        raise RuntimeError("HF_TOKEN is not set")
    turn, _ = run("Should I stop taking it?", ask=boom)
    assert turn.action == "propose_connection" and "not available" in turn.reply


def test_model_failure_on_plain_question_points_to_directory():
    def boom(system, history):
        raise RuntimeError("down")
    turn, _ = run("What does BD mean?", ask=boom)
    assert turn.action == "answer" and "Find a Professional" in turn.reply


def test_system_prompt_forbids_inventing_professionals():
    turn, ask = run("What does BD mean?")
    assert "Never invent the name" in ask.calls[0]


@pytest.mark.parametrize("text", [
    "my lips are swollen", "tongue swelling after tablet", "she fainted", "coughing up blood", "his face is drooping",
])
def test_more_emergency_phrasings(text):
    assert agent.is_emergency(text)


@pytest.mark.parametrize("text", ["What is the dose?", "Is the swelling cream safe?", "How long should I take it?"])
def test_no_false_alarm_on_ordinary_questions(text):
    assert not agent.is_emergency(text)


# ---------- topic restriction (medicine / healthcare only) ----------

@pytest.mark.parametrize("text", [
    "What is the square root of 4?",
    "Calculate 15 * 4",
    "What is 2 + 2?",
    "Solve 2x + 3 = 7",
    "Write a python script to sort a list",
    "What is the capital of France?",
    "Tell me a joke",
])
def test_off_topic_questions_are_blocked_without_calling_llm(text):
    turn, ask = run(text)
    assert turn.action == "out_of_scope"
    assert "medicines" in turn.reply.lower()
    assert ask.calls == []


@pytest.mark.parametrize("text", [
    "What does 1+0+1 mean?",
    "What is 1-0-1?",
    "Is 500 mg + 650 mg safe?",
    "Tell me about Metformin",
    "How many tablets should I take per day?",
    "What is the dose of Paracetamol?",
])
def test_medicine_and_dosage_questions_are_not_blocked(text):
    assert not agent.is_off_topic(text, RX)
    turn, ask = run(text)
    assert turn.action != "out_of_scope"
    assert len(ask.calls) == 1
