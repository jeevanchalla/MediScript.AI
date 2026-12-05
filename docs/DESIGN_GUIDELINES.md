# MediScript AI - Design and Safety Guidelines

Amazon, TCS and similar companies keep their internal design systems private, so this project follows the
**public standards those systems are built on**. What is covered, and what is not, is stated honestly below.

## 1. Standards applied

| Area | Standard | Where it is implemented |
|---|---|---|
| Accessibility | WCAG 2.1 level AA | `ui/theme.py` |
| Contrast | Text >= 4.5:1, control borders >= 3:1 (measured, see docstring in `ui/theme.py`) | colour tokens |
| Keyboard | Visible 3px focus ring on every control | `:focus-visible` rule |
| Touch | 44px minimum target height for buttons | `.stButton > button` |
| Meaning not by colour alone | Every status has a text label ("Error:", "Verified", "Intern doctor") | `notice()`, `badge()`, `field_error()` |
| Motion | `prefers-reduced-motion` respected | end of CSS |
| Structure | One `<h1>` per page, breadcrumb `<nav>`, `<footer role="contentinfo">`, ordered stepper `<ol>` | `page_header()`, `footer()`, `stepper()` |
| Usability | Nielsen's 10 heuristics: visible status, error prevention (consent gate, disabled Send), plain-language errors | all views |
| Layout | 8px spacing grid, 5-step type scale (14/16/20/28/36), one family (IBM Plex Sans), max reading width 75ch | tokens |
| Responsive | Breakpoint at 720px, fluid columns | CSS |
| Privacy | Data minimisation, purpose limitation, explicit consent, retention purge (aligned with the principles of India's DPDP Act 2023; **not** a legal compliance claim) | `directory/store.py`, `views/_shared.py` |

## 2. Not covered (be honest in the viva)

* No automated browser audit (axe / Lighthouse) was run. Run one before submission.
* Streamlit renders its own widgets, so some WCAG items (skip-link, `aria-current` on the sidebar buttons)
  cannot be fully controlled.
* Passcode login is prototype-grade. A real deployment needs e-mail/OTP verification and an identity provider.
* Admin verification is a human check against the council's public register. The software does not call any registry.
* Medicine-to-specialty hints in `directory/matching.py` are a small hand-written heuristic.
* Telugu / Hindi quality of the assistant depends on the hosted model; always verify.

## 3. How the agent stays safe (semi-agent, human in the loop)

1. **Emergency first** - fixed rules, no model. Shows 112 and Tele-MANAS (14416). No booking offered.
2. **Rules, then model** - explicit requests and risky topics (dose change, side effects, pregnancy, allergy, children)
   are detected by rules. The model only helps with languages/paraphrases and its JSON is whitelisted.
3. **Suggest, never send** - the agent can only *prepare* a ranked list. Sharing data needs the patient to press
   "Request consultation", review exactly what is shared, tick consent, and press "Send".
4. **Explainable ranking** - each suggestion lists why it was chosen and any caution.
5. **Only verified people** - pending, rejected and suspended professionals are never shown.
6. **Interns are labelled** and ranked below senior doctors for safety questions.
7. **Contact details never shared** - patients and professionals talk inside the platform only.
8. **Graceful failure** - if the model is down, emergency detection, rules and the directory still work.

## 4. Using the components

```python
from ui import page_header, notice, badge, stepper, card
page_header("Title", "One-sentence purpose", crumbs=["Section", "Page"])
notice("warning", "Short title that carries the meaning", "Detail sentence.")   # info|success|warning|danger
badge("Verified", "ok")                                                        # ok|warn|bad|info|plain
```
Never hard-code colours or CSS in a page: change tokens in `ui/theme.py` instead.

## 5. Running the tests

```
pip install -r requirements-dev.txt
python -m pytest tests -q
```
