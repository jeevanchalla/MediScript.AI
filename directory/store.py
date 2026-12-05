"""
directory/store.py
------------------
Data layer for the professional network: registered intern doctors, senior
doctors and chemists, and the consultation requests patients send them.

Design decisions (explain these in the viva)
  * Only professionals an administrator has VERIFIED are ever shown to patients.
    Self-registration creates a "pending" record, nothing more.
  * Patients do not need an account. A consultation gets a reference code and
    a one-time access code (stored hashed) so only the patient can reopen it.
  * Professionals' phone / email are never shown to patients. All contact
    happens inside the platform, so no personal contact details leak.
  * Patients decide exactly what is shared (question + chosen medicines).
    The prescription image is never shared.
  * Passcodes are stored as salted PBKDF2-SHA256 hashes. Repeated wrong
    passcodes lock the account for a while.
  * An audit log records who changed a status and when (no patient content).

This is a prototype-grade identity system: it is not a substitute for a real
identity provider (OTP / e-mail verification) in a production deployment.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Tuple

DB_PATH = os.environ.get("MEDISCRIPT_NETWORK_DB", "mediscript_network.db")

ROLES: Dict[str, str] = {
    "senior_doctor": "Senior doctor",
    "intern_doctor": "Intern doctor",
    "chemist": "Chemist / pharmacist",
}
ROLE_HELP: Dict[str, str] = {
    "intern_doctor": "Completing a supervised internship. Replies are marked as coming from an intern.",
    "senior_doctor": "Fully registered doctor with at least 3 years since registration.",
    "chemist": "Registered pharmacist who can explain how a medicine is taken and dispensed.",
}
SENIOR_MIN_YEARS = 3

STATUS_PENDING, STATUS_VERIFIED, STATUS_REJECTED, STATUS_SUSPENDED = (
    "pending", "verified", "rejected", "suspended",
)

DOCTOR_QUALIFICATIONS = ["MBBS", "MD", "MS", "DNB", "BDS", "BAMS", "BHMS", "Other"]
CHEMIST_QUALIFICATIONS = ["D.Pharm", "B.Pharm", "M.Pharm", "Pharm.D", "Other"]
SPECIALTIES = [
    "General medicine", "Family medicine", "Paediatrics", "Endocrinology / diabetes",
    "Cardiology", "Infectious disease", "Gynaecology", "Dermatology", "Psychiatry",
    "Respiratory medicine", "Gastroenterology", "Orthopaedics", "Clinical pharmacy",
    "Community pharmacy", "Other",
]
LANGUAGE_OPTIONS = ["English", "Telugu", "Hindi", "Bangla", "Urdu", "Tamil", "Kannada", "Marathi"]
COUNCILS = [
    "National Medical Commission (NMC)", "Telangana State Medical Council",
    "Andhra Pradesh Medical Council", "Other State Medical Council",
    "Telangana State Pharmacy Council", "Andhra Pradesh Pharmacy Council",
    "Other State Pharmacy Council", "Pharmacy Council of India (PCI)",
]
DOCTOR_COUNCILS = [c for c in COUNCILS if "Pharmacy" not in c]
CHEMIST_COUNCILS = [c for c in COUNCILS if "Pharmacy" in c]
CONSULT_MODES = ["Chat"]  # Chat is the only mode implemented in this prototype.


# ------------------------------------------------------------------
# Connection and schema
# ------------------------------------------------------------------

@contextmanager
def connect(path: Optional[str] = None):
    conn = sqlite3.connect(path or DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: Optional[str] = None) -> None:
    with connect(path) as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS professionals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                phone TEXT NOT NULL,
                pass_hash TEXT NOT NULL,
                pass_salt TEXT NOT NULL,
                qualification TEXT,
                specialty TEXT,
                council TEXT,
                reg_number TEXT,
                reg_year INTEGER,
                years_exp INTEGER,
                organization TEXT,
                city TEXT,
                state TEXT,
                languages TEXT,
                bio TEXT,
                availability TEXT,
                accepting INTEGER NOT NULL DEFAULT 1,
                supervisor_name TEXT,
                supervisor_council TEXT,
                supervisor_reg_number TEXT,
                internship_end TEXT,
                drug_licence_no TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                status_note TEXT,
                is_demo INTEGER NOT NULL DEFAULT 0,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                created_at TEXT NOT NULL,
                verified_at TEXT
            );
            CREATE TABLE IF NOT EXISTS consults (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ref TEXT NOT NULL UNIQUE,
                access_hash TEXT NOT NULL,
                access_salt TEXT NOT NULL,
                professional_id INTEGER NOT NULL REFERENCES professionals(id),
                patient_alias TEXT,
                language TEXT,
                urgency TEXT NOT NULL DEFAULT 'routine',
                topic TEXT,
                shared_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'requested',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS consult_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                consult_id INTEGER NOT NULL REFERENCES consults(id) ON DELETE CASCADE,
                sender TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT
            );
            CREATE TABLE IF NOT EXISTS shop_medicines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                professional_id INTEGER NOT NULL REFERENCES professionals(id) ON DELETE CASCADE,
                medicine_name TEXT NOT NULL,
                generic_name TEXT,
                strength TEXT,
                in_stock INTEGER NOT NULL DEFAULT 1,
                UNIQUE(professional_id, medicine_name)
            );
            CREATE INDEX IF NOT EXISTS idx_pro_status ON professionals(status, role);
            CREATE INDEX IF NOT EXISTS idx_consult_pro ON consults(professional_id, status);
            CREATE INDEX IF NOT EXISTS idx_shop_meds_pro ON shop_medicines(professional_id, in_stock);
            """
        )


def _utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _now() -> str:
    return _utc().replace(microsecond=0).isoformat() + "Z"


def audit(actor: str, action: str, detail: str = "", path: Optional[str] = None) -> None:
    with connect(path) as c:
        c.execute(
            "INSERT INTO audit_log(ts, actor, action, detail) VALUES (?,?,?,?)",
            (_now(), actor, action, detail[:300]),
        )


# ------------------------------------------------------------------
# Secrets
# ------------------------------------------------------------------

_ITERATIONS = 200_000


def hash_secret(secret: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, _ITERATIONS)
    return digest.hex(), salt.hex()


def verify_secret(secret: str, hash_hex: str, salt_hex: str) -> bool:
    candidate, _ = hash_secret(secret, salt_hex)
    return hmac.compare_digest(candidate, hash_hex)


# ------------------------------------------------------------------
# Validation (pure functions: easy to test, no database needed)
# ------------------------------------------------------------------

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE_RE = re.compile(r"^[6-9]\d{9}$")
_REG_RE = re.compile(r"^[A-Za-z0-9/\-]{4,24}$")


def normalise_phone(raw: str) -> str:
    digits = re.sub(r"[^\d]", "", raw or "")
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    if digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    return digits


def validate_registration(data: dict, today: Optional[date] = None) -> Dict[str, str]:
    """Return {field: message}. Empty dict means valid. Messages say what to fix."""
    today = today or date.today()
    errors: Dict[str, str] = {}
    role = data.get("role")
    if role not in ROLES:
        errors["role"] = "Choose who you are registering as."
        return errors

    name = (data.get("full_name") or "").strip()
    if not 3 <= len(name) <= 80:
        errors["full_name"] = "Enter your full name as it appears on your registration (3-80 characters)."

    if not _EMAIL_RE.match((data.get("email") or "").strip()):
        errors["email"] = "Enter a valid e-mail address, for example name@hospital.org."

    if not _PHONE_RE.match(normalise_phone(data.get("phone", ""))):
        errors["phone"] = "Enter a 10-digit Indian mobile number starting with 6, 7, 8 or 9."

    pw = data.get("passcode") or ""
    if len(pw) < 8 or not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
        errors["passcode"] = "Use at least 8 characters with at least one letter and one number."
    elif pw != data.get("passcode_confirm"):
        errors["passcode_confirm"] = "The two passcodes do not match."

    if not data.get("languages"):
        errors["languages"] = "Select at least one language you can consult in."
    if not (data.get("city") or "").strip():
        errors["city"] = "Enter your city or town."
    if len((data.get("bio") or "")) > 400:
        errors["bio"] = "Keep the introduction under 400 characters."
    if not (data.get("availability") or "").strip():
        errors["availability"] = "Tell patients when you usually reply, for example 'Mon-Fri 6-9 pm'."

    reg = (data.get("reg_number") or "").strip()
    if not _REG_RE.match(reg):
        errors["reg_number"] = (
            "Enter the registration number exactly as issued (4-24 letters, numbers, / or -)."
        )
    if not data.get("council"):
        errors["council"] = "Select the council that issued your registration."

    if role in ("senior_doctor", "intern_doctor"):
        if not data.get("qualification"):
            errors["qualification"] = "Select your qualification."
        if not data.get("specialty"):
            errors["specialty"] = "Select your specialty or area of interest."
        if not (data.get("organization") or "").strip():
            errors["organization"] = "Enter the hospital, clinic or college where you work."

    if role == "senior_doctor":
        year = data.get("reg_year")
        if not isinstance(year, int) or not 1950 <= year <= today.year:
            errors["reg_year"] = f"Enter the year of registration (1950-{today.year})."
        elif today.year - year < SENIOR_MIN_YEARS:
            errors["reg_year"] = (
                f"A senior doctor needs at least {SENIOR_MIN_YEARS} years since registration. "
                "Register as an intern doctor instead."
            )

    if role == "intern_doctor":
        end = data.get("internship_end")
        if not isinstance(end, date):
            errors["internship_end"] = "Enter the date your internship ends."
        elif end < today:
            errors["internship_end"] = "Your internship end date is in the past. Register as a senior doctor if you are fully registered."
        if not (data.get("supervisor_name") or "").strip():
            errors["supervisor_name"] = "Enter your supervising doctor's name."
        sreg = (data.get("supervisor_reg_number") or "").strip()
        if not _REG_RE.match(sreg):
            errors["supervisor_reg_number"] = "Enter your supervisor's registration number (4-24 characters)."

    if role == "chemist":
        if not data.get("qualification"):
            errors["qualification"] = "Select your pharmacy qualification."
        if not (data.get("organization") or "").strip():
            errors["organization"] = "Enter the name of your pharmacy or hospital."

    for key, msg in (
        ("consent_accuracy", "Confirm that your details are accurate."),
        ("consent_terms", "Accept the professional terms to continue."),
        ("consent_directory", "Allow listing in the directory so patients can find you."),
    ):
        if not data.get(key):
            errors[key] = msg
    return errors


# ------------------------------------------------------------------
# Professionals
# ------------------------------------------------------------------

def register_professional(data: dict, path: Optional[str] = None) -> Tuple[Optional[int], Dict[str, str]]:
    errors = validate_registration(data)
    if errors:
        return None, errors
    email = data["email"].strip().lower()
    pw_hash, pw_salt = hash_secret(data["passcode"])
    try:
        with connect(path) as c:
            cur = c.execute(
                """
                INSERT INTO professionals (
                    role, full_name, email, phone, pass_hash, pass_salt, qualification, specialty,
                    council, reg_number, reg_year, years_exp, organization, city, state, languages,
                    bio, availability, supervisor_name, supervisor_council, supervisor_reg_number,
                    internship_end, drug_licence_no, status, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    data["role"], data["full_name"].strip(), email, normalise_phone(data["phone"]),
                    pw_hash, pw_salt, data.get("qualification"), data.get("specialty"),
                    data.get("council"), data["reg_number"].strip().upper(), data.get("reg_year"),
                    data.get("years_exp"), (data.get("organization") or "").strip(),
                    data["city"].strip(), data.get("state"), ",".join(data["languages"]),
                    (data.get("bio") or "").strip(), data["availability"].strip(),
                    (data.get("supervisor_name") or "").strip() or None,
                    data.get("supervisor_council"),
                    (data.get("supervisor_reg_number") or "").strip().upper() or None,
                    data["internship_end"].isoformat() if isinstance(data.get("internship_end"), date) else None,
                    (data.get("drug_licence_no") or "").strip() or None,
                    STATUS_PENDING, _now(),
                ),
            )
            new_id = cur.lastrowid
    except sqlite3.IntegrityError:
        return None, {"email": "An account with this e-mail already exists. Sign in from the Professional Portal."}
    audit("system", "registered", f"professional {new_id} role={data['role']}", path)
    return new_id, {}


def get_professional(pro_id: int, path: Optional[str] = None) -> Optional[sqlite3.Row]:
    with connect(path) as c:
        return c.execute("SELECT * FROM professionals WHERE id=?", (pro_id,)).fetchone()


def list_professionals(
    status: Optional[str] = None, role: Optional[str] = None, path: Optional[str] = None
) -> List[sqlite3.Row]:
    q, args = "SELECT * FROM professionals WHERE 1=1", []
    if status:
        q += " AND status=?"
        args.append(status)
    if role:
        q += " AND role=?"
        args.append(role)
    q += " ORDER BY created_at DESC"
    with connect(path) as c:
        return c.execute(q, args).fetchall()


def set_status(pro_id: int, status: str, note: str, actor: str, path: Optional[str] = None) -> None:
    if status not in (STATUS_PENDING, STATUS_VERIFIED, STATUS_REJECTED, STATUS_SUSPENDED):
        raise ValueError("bad status")
    with connect(path) as c:
        c.execute(
            "UPDATE professionals SET status=?, status_note=?, verified_at=? WHERE id=?",
            (status, note[:300], _now() if status == STATUS_VERIFIED else None, pro_id),
        )
    audit(actor, f"status:{status}", f"professional {pro_id}", path)


def set_accepting(pro_id: int, accepting: bool, path: Optional[str] = None) -> None:
    with connect(path) as c:
        c.execute("UPDATE professionals SET accepting=? WHERE id=?", (1 if accepting else 0, pro_id))


def open_load(pro_id: int, path: Optional[str] = None) -> int:
    with connect(path) as c:
        return c.execute(
            "SELECT COUNT(*) FROM consults WHERE professional_id=? AND status IN ('requested','accepted')",
            (pro_id,),
        ).fetchone()[0]


_MAX_ATTEMPTS = 5
_LOCK_MINUTES = 15


def authenticate(email: str, passcode: str, path: Optional[str] = None) -> Tuple[Optional[sqlite3.Row], str]:
    """Return (row, message). The message never reveals whether the e-mail exists."""
    generic = "E-mail or passcode is not correct."
    with connect(path) as c:
        row = c.execute("SELECT * FROM professionals WHERE email=?", ((email or "").strip().lower(),)).fetchone()
        if row is None:
            hash_secret(passcode or "x")  # keep timing similar
            return None, generic
        if row["locked_until"] and row["locked_until"] > _now():
            return None, f"Too many attempts. Try again after {_LOCK_MINUTES} minutes."
        if verify_secret(passcode or "", row["pass_hash"], row["pass_salt"]):
            c.execute("UPDATE professionals SET failed_attempts=0, locked_until=NULL WHERE id=?", (row["id"],))
            return row, "ok"
        attempts = row["failed_attempts"] + 1
        locked = None
        if attempts >= _MAX_ATTEMPTS:
            locked = (_utc() + timedelta(minutes=_LOCK_MINUTES)).replace(microsecond=0).isoformat() + "Z"
            attempts = 0
        c.execute("UPDATE professionals SET failed_attempts=?, locked_until=? WHERE id=?", (attempts, locked, row["id"]))
        return None, generic


# ------------------------------------------------------------------
# Consultations
# ------------------------------------------------------------------

_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I confusion


def _code(n: int) -> str:
    return "".join(secrets.choice(_CODE_ALPHABET) for _ in range(n))


def create_consult(
    professional_id: int,
    question: str,
    medicines: List[dict],
    language: str = "English",
    urgency: str = "routine",
    patient_alias: str = "",
    topic: str = "",
    path: Optional[str] = None,
) -> Tuple[str, str]:
    """Create a consultation request. Returns (reference, access_code).
    The access code is shown to the patient once and stored only as a hash."""
    question = (question or "").strip()
    if not question:
        raise ValueError("A question is required.")
    if urgency not in ("routine", "soon"):
        urgency = "routine"
    ref, access = "MS-" + _code(6), _code(8)
    a_hash, a_salt = hash_secret(access)
    shared = json.dumps(
        {"question": question[:1000], "medicines": medicines[:12]}, ensure_ascii=False
    )
    now = _now()
    with connect(path) as c:
        pro = c.execute("SELECT status FROM professionals WHERE id=?", (professional_id,)).fetchone()
        if pro is None or pro["status"] != STATUS_VERIFIED:
            raise ValueError("This professional is not available.")
        cur = c.execute(
            """INSERT INTO consults(ref, access_hash, access_salt, professional_id, patient_alias, language,
               urgency, topic, shared_json, status, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ref, a_hash, a_salt, professional_id, (patient_alias or "").strip()[:40] or None, language,
             urgency, (topic or "")[:120], shared, "requested", now, now),
        )
        c.execute(
            "INSERT INTO consult_messages(consult_id, sender, body, created_at) VALUES (?,?,?,?)",
            (cur.lastrowid, "patient", question[:1000], now),
        )
    audit("patient", "consult_created", f"ref={ref} professional={professional_id}", path)
    return ref, access


def open_consult_as_patient(ref: str, access_code: str, path: Optional[str] = None) -> Optional[sqlite3.Row]:
    with connect(path) as c:
        row = c.execute(
            """SELECT c.*, p.full_name AS pro_name, p.role AS pro_role, p.organization AS pro_org,
                      p.supervisor_name AS pro_supervisor
               FROM consults c JOIN professionals p ON p.id = c.professional_id WHERE c.ref=?""",
            ((ref or "").strip().upper(),),
        ).fetchone()
    if row is None:
        hash_secret(access_code or "x")
        return None
    return row if verify_secret((access_code or "").strip().upper(), row["access_hash"], row["access_salt"]) else None


def get_consult(consult_id: int, path: Optional[str] = None) -> Optional[sqlite3.Row]:
    with connect(path) as c:
        return c.execute("SELECT * FROM consults WHERE id=?", (consult_id,)).fetchone()


def consults_for_professional(pro_id: int, path: Optional[str] = None) -> List[sqlite3.Row]:
    with connect(path) as c:
        return c.execute(
            "SELECT * FROM consults WHERE professional_id=? ORDER BY "
            "CASE status WHEN 'requested' THEN 0 WHEN 'accepted' THEN 1 ELSE 2 END, "
            "CASE urgency WHEN 'soon' THEN 0 ELSE 1 END, created_at DESC",
            (pro_id,),
        ).fetchall()


def messages(consult_id: int, path: Optional[str] = None) -> List[sqlite3.Row]:
    with connect(path) as c:
        return c.execute(
            "SELECT * FROM consult_messages WHERE consult_id=? ORDER BY id", (consult_id,)
        ).fetchall()


def post_message(consult_id: int, sender: str, body: str, path: Optional[str] = None) -> None:
    if sender not in ("patient", "professional", "system"):
        raise ValueError("bad sender")
    body = (body or "").strip()
    if not body:
        raise ValueError("Message is empty.")
    now = _now()
    with connect(path) as c:
        status = c.execute("SELECT status FROM consults WHERE id=?", (consult_id,)).fetchone()
        if status is None:
            raise ValueError("Consultation not found.")
        if status["status"] in ("declined", "closed") and sender != "system":
            raise ValueError("This consultation is closed.")
        c.execute(
            "INSERT INTO consult_messages(consult_id, sender, body, created_at) VALUES (?,?,?,?)",
            (consult_id, sender, body[:2000], now),
        )
        c.execute("UPDATE consults SET updated_at=? WHERE id=?", (now, consult_id))


def set_consult_status(consult_id: int, status: str, path: Optional[str] = None) -> None:
    if status not in ("requested", "accepted", "declined", "closed"):
        raise ValueError("bad status")
    with connect(path) as c:
        c.execute("UPDATE consults SET status=?, updated_at=? WHERE id=?", (status, _now(), consult_id))


def purge_closed(days: int = 30, path: Optional[str] = None) -> int:
    """Delete closed/declined consultations older than `days` (data minimisation)."""
    cutoff = (_utc() - timedelta(days=days)).replace(microsecond=0).isoformat() + "Z"
    with connect(path) as c:
        cur = c.execute(
            "DELETE FROM consults WHERE status IN ('closed','declined') AND updated_at < ?", (cutoff,)
        )
        return cur.rowcount


# ------------------------------------------------------------------
# Demo data (clearly marked so it is never mistaken for real people)
# ------------------------------------------------------------------

_DEMO = [
    dict(role="senior_doctor", full_name="Dr. Sample Physician (Demo)", specialty="General medicine",
         qualification="MD", years_exp=12, reg_year=2011, organization="Demo General Hospital",
         city="Hyderabad", languages=["English", "Telugu", "Hindi"], availability="Mon-Sat 6-9 pm",
         bio="Demo profile for testing the recommendation flow."),
    dict(role="senior_doctor", full_name="Dr. Sample Endocrinologist (Demo)", specialty="Endocrinology / diabetes",
         qualification="MD", years_exp=9, reg_year=2014, organization="Demo Diabetes Centre",
         city="Hyderabad", languages=["English", "Telugu"], availability="Mon-Fri 5-8 pm",
         bio="Demo profile for testing the recommendation flow."),
    dict(role="senior_doctor", full_name="Dr. Sample Paediatrician (Demo)", specialty="Paediatrics",
         qualification="MD", years_exp=8, reg_year=2015, organization="Demo Children's Clinic",
         city="Secunderabad", languages=["English", "Hindi", "Urdu"], availability="Daily 10 am-12 noon",
         bio="Demo profile for testing the recommendation flow."),
    dict(role="intern_doctor", full_name="Dr. Sample Intern (Demo)", specialty="Family medicine",
         qualification="MBBS", years_exp=0, reg_year=None, organization="Demo Medical College",
         city="Hyderabad", languages=["English", "Telugu", "Hindi"], availability="Daily 7-9 pm",
         bio="Demo intern profile.", supervisor_name="Dr. Sample Physician (Demo)",
         supervisor_reg_number="DEMO-0001", internship_end="2099-12-31"),
    dict(role="chemist", full_name="Sample Pharmacist (Demo)", specialty="Community pharmacy",
         qualification="B.Pharm", years_exp=6, reg_year=2018, organization="Demo Pharmacy",
         city="Hyderabad", languages=["English", "Telugu", "Hindi"], availability="Daily 9 am-9 pm",
         bio="Demo profile for testing the recommendation flow."),
    dict(role="chemist", full_name="Sample Clinical Pharmacist (Demo)", specialty="Clinical pharmacy",
         qualification="Pharm.D", years_exp=4, reg_year=2020, organization="Demo Hospital Pharmacy",
         city="Hyderabad", languages=["English", "Bangla", "Hindi"], availability="Mon-Fri 2-6 pm",
         bio="Demo profile for testing the recommendation flow."),
]


def seed_demo(path: Optional[str] = None) -> int:
    """Insert verified demo professionals (idempotent). Returns how many were added."""
    added = 0
    with connect(path) as c:
        for i, d in enumerate(_DEMO, start=1):
            email = f"demo{i}@example.invalid"
            if c.execute("SELECT 1 FROM professionals WHERE email=?", (email,)).fetchone():
                continue
            pw_hash, pw_salt = hash_secret(secrets.token_urlsafe(16))  # nobody can sign in to a demo profile
            c.execute(
                """INSERT INTO professionals (role, full_name, email, phone, pass_hash, pass_salt, qualification,
                   specialty, council, reg_number, reg_year, years_exp, organization, city, state, languages, bio,
                   availability, supervisor_name, supervisor_reg_number, internship_end, status, status_note,
                   is_demo, created_at, verified_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (d["role"], d["full_name"], email, "9000000000", pw_hash, pw_salt, d["qualification"], d["specialty"],
                 "Demo data", f"DEMO-{i:04d}", d.get("reg_year"), d["years_exp"], d["organization"], d["city"],
                 "Telangana", ",".join(d["languages"]), d["bio"], d["availability"], d.get("supervisor_name"),
                 d.get("supervisor_reg_number"), d.get("internship_end"), STATUS_VERIFIED, "Demo profile", 1,
                 _now(), _now()),
            )
            added += 1
    return added


def remove_demo(path: Optional[str] = None) -> int:
    with connect(path) as c:
        ids = [r[0] for r in c.execute("SELECT id FROM professionals WHERE is_demo=1").fetchall()]
        for pid in ids:
            c.execute("DELETE FROM consults WHERE professional_id=?", (pid,))
        cur = c.execute("DELETE FROM professionals WHERE is_demo=1")
        return cur.rowcount


# ------------------------------------------------------------------
# Medical shop medicine inventory + Guest profiles
# ------------------------------------------------------------------

GUEST_DOCTOR_EMAIL = "guest.doctor@mediscript.in"
GUEST_DOCTOR_PHONE = "7396188626"
GUEST_DOCTOR_PASSCODE = "GuestDoc123"

GUEST_SHOP_EMAIL = "guest.shop@mediscript.in"
GUEST_SHOP_PHONE = "7396188627"
GUEST_SHOP_PASSCODE = "GuestShop123"

GUEST_SHOP_MEDICINES = [
    ("Cabugolin", "Cabergoline", "0.25 mg"),
    ("Dailyshine 60k", "Cholecalciferol (Vitamin D3)", "60k"),
    ("Methycal 60k", "Cholecalciferol (Vitamin D3)", "60k"),
    ("Devira 60k", "Cholecalciferol (Vitamin D3)", "60k"),
    ("Thyronorm", "Thyroxine", "50 mcg"),
    ("Paracetamol", "Paracetamol", "500 mg"),
    ("Dolo 650", "Paracetamol", "650 mg"),
    ("Augmentin 625", "Amoxicillin + Clavulanic Acid", "625 mg"),
    ("Metformin", "Metformin", "500 mg"),
    ("Pantoprazole", "Pantoprazole", "40 mg"),
    ("Azithromycin", "Azithromycin", "500 mg"),
    ("Cetirizine", "Cetirizine", "10 mg"),
    ("Amlodipine", "Amlodipine", "5 mg"),
    ("Atorvastatin", "Atorvastatin", "10 mg"),
    ("Shelcal 500", "Calcium + Vitamin D3", "500 mg"),
    ("Montair LC", "Montelukast + Levocetirizine", "10 mg"),
]


def set_shop_medicine(
    pro_id: int,
    medicine_name: str,
    generic_name: str = "",
    strength: str = "",
    in_stock: bool = True,
    path: Optional[str] = None,
) -> None:
    """Insert or update a medicine in a medical shop's stock list."""
    name = (medicine_name or "").strip()[:120]
    if not name:
        raise ValueError("Medicine name is required.")
    with connect(path) as c:
        c.execute(
            """
            INSERT INTO shop_medicines (professional_id, medicine_name, generic_name, strength, in_stock)
            VALUES (?,?,?,?,?)
            ON CONFLICT(professional_id, medicine_name) DO UPDATE SET
                generic_name=excluded.generic_name,
                strength=excluded.strength,
                in_stock=excluded.in_stock
            """,
            (
                pro_id,
                name,
                (generic_name or "").strip()[:120] or None,
                (strength or "").strip()[:60] or None,
                1 if in_stock else 0,
            ),
        )


def list_shop_medicines(
    pro_id: int,
    only_in_stock: bool = False,
    path: Optional[str] = None,
) -> List[sqlite3.Row]:
    q = "SELECT * FROM shop_medicines WHERE professional_id=?"
    if only_in_stock:
        q += " AND in_stock=1"
    q += " ORDER BY medicine_name COLLATE NOCASE"
    with connect(path) as c:
        return c.execute(q, (pro_id,)).fetchall()


def remove_shop_medicine(med_id: int, pro_id: int, path: Optional[str] = None) -> None:
    with connect(path) as c:
        c.execute("DELETE FROM shop_medicines WHERE id=? AND professional_id=?", (med_id, pro_id))


def match_shop_stock(
    pro_id: int,
    requested_medicines: Iterable[dict],
    path: Optional[str] = None,
) -> Dict[str, object]:
    """Compare prescribed medicines (supports '/' brand alternatives) against a shop's stock."""
    stocked = list_shop_medicines(pro_id, only_in_stock=True, path=path)
    matched: List[dict] = []
    missing: List[str] = []

    for req in requested_medicines:
        med_name = (req.get("medicine") or "").strip()
        req_generic = (req.get("generic_name") or "").strip().lower()
        if not med_name:
            continue
        variants = [v.strip().lower() for v in med_name.split("/") if v.strip()]
        hit = None
        for row in stocked:
            s_name = (row["medicine_name"] or "").strip().lower()
            s_gen = (row["generic_name"] or "").strip().lower()
            if any(v in s_name or s_name in v for v in variants):
                hit = row
                break
            if req_generic and s_gen and (req_generic in s_gen or s_gen in req_generic):
                hit = row
                break
        if hit is not None:
            matched.append(
                {
                    "requested": med_name,
                    "stocked_as": hit["medicine_name"],
                    "generic_name": hit["generic_name"] or "",
                    "strength": hit["strength"] or "",
                }
            )
        else:
            missing.append(med_name)

    return {
        "matched": matched,
        "missing": missing,
        "total_stocked": len(stocked),
        "stocked_list": [
            {
                "medicine_name": r["medicine_name"],
                "generic_name": r["generic_name"] or "",
                "strength": r["strength"] or "",
            }
            for r in stocked
        ],
    }


def seed_guest_profiles(path: Optional[str] = None) -> Dict[str, int]:
    """
    Insert the verified Guest Doctor (phone 7396188626) and Guest Medical Shop
    with pre-stocked medicines (idempotent). Returns counts of profiles and medicines added.
    """
    init_db(path)
    added_pros = 0
    added_meds = 0
    now = _now()

    with connect(path) as c:
        doc_row = c.execute("SELECT id FROM professionals WHERE email=?", (GUEST_DOCTOR_EMAIL,)).fetchone()
        if doc_row is None:
            pw_hash, pw_salt = hash_secret(GUEST_DOCTOR_PASSCODE)
            c.execute(
                """INSERT INTO professionals (
                    role, full_name, email, phone, pass_hash, pass_salt, qualification, specialty,
                    council, reg_number, reg_year, years_exp, organization, city, state, languages,
                    bio, availability, status, status_note, is_demo, created_at, verified_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "senior_doctor", "Dr. Guest Doctor", GUEST_DOCTOR_EMAIL, GUEST_DOCTOR_PHONE,
                    pw_hash, pw_salt, "MBBS, MD", "General medicine",
                    "Telangana State Medical Council", "GUEST-DOC-7396", 2016, 10,
                    "Guest Medical Clinic", "Hyderabad", "Telangana", "English,Telugu,Hindi",
                    "Guest senior doctor profile (phone 7396188626) for prescription questions and consultations.",
                    "Daily 9 am - 9 pm", STATUS_VERIFIED, "Guest doctor profile", 0, now, now,
                ),
            )
            added_pros += 1

        shop_row = c.execute("SELECT id FROM professionals WHERE email=?", (GUEST_SHOP_EMAIL,)).fetchone()
        if shop_row is None:
            pw_hash, pw_salt = hash_secret(GUEST_SHOP_PASSCODE)
            cur = c.execute(
                """INSERT INTO professionals (
                    role, full_name, email, phone, pass_hash, pass_salt, qualification, specialty,
                    council, reg_number, reg_year, years_exp, organization, city, state, languages,
                    bio, availability, drug_licence_no, status, status_note, is_demo, created_at, verified_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "chemist", "Guest Medical Shop Pharmacist", GUEST_SHOP_EMAIL, GUEST_SHOP_PHONE,
                    pw_hash, pw_salt, "B.Pharm", "Community pharmacy",
                    "Telangana State Pharmacy Council", "GUEST-PHARM-01", None, 7,
                    "Guest Medical Shop & Pharmacy", "Hyderabad", "Telangana", "English,Telugu,Hindi",
                    "Guest medical shop stocked with prescription and everyday medicines.",
                    "Daily 8 am - 11 pm", "DL-TS-GUEST-01", STATUS_VERIFIED,
                    "Guest medical shop profile", 0, now, now,
                ),
            )
            shop_id = cur.lastrowid
            added_pros += 1
        else:
            shop_id = shop_row["id"]

        for med_name, generic, strength in GUEST_SHOP_MEDICINES:
            existing = c.execute(
                "SELECT 1 FROM shop_medicines WHERE professional_id=? AND medicine_name=?",
                (shop_id, med_name),
            ).fetchone()
            if existing is None:
                c.execute(
                    "INSERT INTO shop_medicines (professional_id, medicine_name, generic_name, strength, in_stock) VALUES (?,?,?,?,1)",
                    (shop_id, med_name, generic, strength),
                )
                added_meds += 1

    return {"professionals_added": added_pros, "medicines_added": added_meds}
