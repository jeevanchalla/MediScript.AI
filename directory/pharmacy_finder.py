"""
directory/pharmacy_finder.py
----------------------------
Finds the nearest medical shops / pharmacies where a patient can look for ALL
medicines on their prescription, combining:

  1. Live nearby pharmacies from OpenStreetMap (Nominatim + Overpass API) when
     an area, city, PIN code or coordinates are provided.
  2. Verified chemists / pharmacies registered in MediScript's own directory
     (so the patient can ask them about stock before going).
  3. A complete medicine checklist (with generic/salt names where known) and
     direct Google Maps / OpenStreetMap links as a zero-failure fallback.

Honesty & safety rule:
  OpenStreetMap does not provide live shelf inventory for local shops, so this
  module never invents stock guarantees. It highlights hospital/24x7/chain
  pharmacies (most likely to carry all specialty items in one stop) and lets
  patients confirm availability with a verified pharmacist inside the app.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional
from urllib.parse import quote_plus

import requests

from . import store

try:
    from nlp.medicine_db import generic_of
except Exception:  # pragma: no cover - defensive fallback for isolated tests
    def generic_of(_name: str):
        return None


_USER_AGENT = "MediScriptAI/1.0 (prescription-pharmacy-finder)"
_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_OVERPASS_URL = "https://overpass-api.de/api/interpreter"

_PRIORITY_SHOP_HINTS = (
    "apollo",
    "medplus",
    "wellness",
    "jan aushadhi",
    "janaushadhi",
    "hospital",
    "clinic",
    "24x7",
    "24/7",
    "frank ross",
    "hetero",
    "dawaa dost",
    "guardian",
    "1mg",
    "pharmeasy",
)

_PINCODE_RE = re.compile(r"\b([1-9]\d{5})\b")
_COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")
_LOC_PHRASE_RE = re.compile(
    r"\b(?:near|around|in|at|close to|nearby)\s+([A-Za-z0-9][A-Za-z0-9\s,.\-]{1,60})",
    re.IGNORECASE,
)
_GENERIC_LOC_STOPWORDS = re.compile(
    r"^(?:me|my location|my area|here|this area|the|a|an|all|these|my)?\s*"
    r"(?:medical\s*(?:shop|store|stores|shops)|pharmacy|pharmacies|chemist|chemists|drug\s*store|medicines?|tablets?|drugs?|prescription)?$",
    re.IGNORECASE,
)
_TRAILING_NOISE_RE = re.compile(
    r"\b(?:where|which|can i|to|find|get|buy|all|these|my|the|medicines?|tablets?|drugs?|"
    r"medical\s*(?:shop|store|stores|shops)|pharmacy|pharmacies|chemist|chemists|please)\b.*$",
    re.IGNORECASE,
)


def extract_location_from_text(text: str) -> str:
    """Pull a city, area, PIN code or lat,lon out of a patient's message."""
    raw = (text or "").strip()
    if not raw:
        return ""

    coord_match = _COORD_RE.match(raw)
    if coord_match:
        return f"{coord_match.group(1)},{coord_match.group(2)}"

    for match in _LOC_PHRASE_RE.finditer(raw):
        candidate = match.group(1).strip(" ?.,!")
        candidate = _TRAILING_NOISE_RE.sub("", candidate).strip(" ?.,!")
        if candidate and not _GENERIC_LOC_STOPWORDS.match(candidate):
            return candidate

    pin_match = _PINCODE_RE.search(raw)
    if pin_match:
        return pin_match.group(1)

    return ""


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def geocode_location(query: str) -> Optional[Dict]:
    """Resolve an area, city, PIN code or 'lat,lon' to {lat, lon, display_name}."""
    cleaned = (query or "").strip()
    if not cleaned:
        return None

    coord_match = _COORD_RE.match(cleaned)
    if coord_match:
        lat, lon = float(coord_match.group(1)), float(coord_match.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return {"lat": lat, "lon": lon, "display_name": f"{lat:.4f}, {lon:.4f}"}
        return None

    attempts = [cleaned]
    if _PINCODE_RE.fullmatch(cleaned) or "," not in cleaned:
        attempts.append(f"{cleaned}, India")

    headers = {"User-Agent": _USER_AGENT}
    for q in attempts:
        try:
            resp = requests.get(
                _NOMINATIM_URL,
                params={"q": q, "format": "json", "limit": 1, "addressdetails": 1},
                headers=headers,
                timeout=6,
            )
            resp.raise_for_status()
            rows = resp.json()
            if isinstance(rows, list) and rows:
                top = rows[0]
                return {
                    "lat": float(top["lat"]),
                    "lon": float(top["lon"]),
                    "display_name": str(top.get("display_name") or cleaned),
                }
        except Exception:
            continue
    return None


def _format_osm_address(tags: dict) -> str:
    if tags.get("addr:full"):
        return str(tags["addr:full"]).strip()
    parts = [
        tags.get("addr:housenumber"),
        tags.get("addr:street"),
        tags.get("addr:suburb") or tags.get("addr:neighbourhood"),
        tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:village"),
        tags.get("addr:postcode"),
    ]
    return ", ".join(str(p).strip() for p in parts if p)


def _is_priority_shop(name: str, tags: dict) -> bool:
    low = (name or "").lower()
    hours = str(tags.get("opening_hours") or "").lower()
    if "24/7" in hours:
        return True
    return any(hint in low for hint in _PRIORITY_SHOP_HINTS)


def find_nearby_osm_pharmacies(
    lat: float,
    lon: float,
    radius_m: int = 5000,
    limit: int = 8,
) -> Optional[List[Dict]]:
    """
    Query Overpass API for pharmacies around (lat, lon).
    Returns a sorted list of shop dicts, or None if the lookup failed.
    """
    query = (
        f"[out:json][timeout:10];"
        f"("
        f'node["amenity"="pharmacy"](around:{int(radius_m)},{lat},{lon});'
        f'way["amenity"="pharmacy"](around:{int(radius_m)},{lat},{lon});'
        f");out center;"
    )
    try:
        resp = requests.post(
            _OVERPASS_URL,
            data={"data": query},
            headers={"User-Agent": _USER_AGENT},
            timeout=10,
        )
        resp.raise_for_status()
        elements = resp.json().get("elements") or []
    except Exception:
        return None

    seen = set()
    shops: List[Dict] = []
    for el in elements:
        tags = el.get("tags") or {}
        center = el.get("center") or {}
        p_lat = el.get("lat") if el.get("lat") is not None else center.get("lat")
        p_lon = el.get("lon") if el.get("lon") is not None else center.get("lon")
        if p_lat is None or p_lon is None:
            continue
        p_lat, p_lon = float(p_lat), float(p_lon)
        raw_name = (tags.get("name") or tags.get("brand") or "").strip()
        named = bool(raw_name)
        name = raw_name or "Medical Shop / Pharmacy"
        dedup_key = (name.lower(), round(p_lat, 4), round(p_lon, 4))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        address = _format_osm_address(tags)
        dist = round(haversine_km(lat, lon, p_lat, p_lon), 2)
        phone = str(tags.get("phone") or tags.get("contact:phone") or "").strip()
        hours = str(tags.get("opening_hours") or "").strip()
        shops.append(
            {
                "name": name,
                "named": named,
                "address": address,
                "distance_km": dist,
                "lat": p_lat,
                "lon": p_lon,
                "phone": phone,
                "opening_hours": hours,
                "is_priority_one_stop": _is_priority_shop(name, tags),
                "maps_url": f"https://www.google.com/maps/search/?api=1&query={p_lat},{p_lon}",
                "osm_url": f"https://www.openstreetmap.org/?mlat={p_lat}&mlon={p_lon}#map=17/{p_lat}/{p_lon}",
            }
        )

    shops.sort(key=lambda s: (s["distance_km"], 0 if s["named"] else 1))
    return shops[:limit]


def find_directory_pharmacies(
    location: str = "",
    limit: int = 5,
    db_path: Optional[str] = None,
    checklist: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Return verified, accepting chemists from the local MediScript directory with stock matches."""
    try:
        chemists = store.list_professionals(
            status=store.STATUS_VERIFIED, role="chemist", path=db_path
        )
    except Exception:
        return []

    tokens = [t.lower() for t in re.split(r"[\s,]+", location or "") if len(t) >= 3]
    ranked = []
    for pro in chemists:
        if not pro["accepting"]:
            continue
        hay = " ".join(
            str(pro[k] or "") for k in ("city", "state", "organization")
        ).lower()
        matched_loc = bool(tokens) and any(tok in hay for tok in tokens)
        try:
            stock = store.match_shop_stock(pro["id"], checklist or [], path=db_path)
        except Exception:
            stock = {"matched": [], "missing": [], "total_stocked": 0, "stocked_list": []}
        ranked.append(
            {
                "id": pro["id"],
                "full_name": pro["full_name"],
                "organization": pro["organization"] or "Pharmacy",
                "city": pro["city"] or "",
                "state": pro["state"] or "",
                "availability": pro["availability"] or "",
                "languages": pro["languages"] or "",
                "is_demo": bool(pro["is_demo"]),
                "location_matched": matched_loc,
                "matched_medicines": stock["matched"],
                "missing_medicines": stock["missing"],
                "total_stocked": stock["total_stocked"],
                "stocked_list": stock["stocked_list"],
            }
        )
    ranked.sort(
        key=lambda c: (
            -len(c["matched_medicines"]),
            not c["location_matched"],
            c["is_demo"],
            -c["total_stocked"],
            c["organization"],
        )
    )
    return ranked[:limit]


def build_medicine_checklist(prescription: Optional[dict]) -> List[Dict]:
    """Return ALL medicines on the prescription with generic hints and verify flags."""
    items: List[Dict] = []
    for med in (prescription or {}).get("medicines", []):
        name = (med.get("medicine") or "").strip()
        if not name:
            continue
        generic = (med.get("generic_name") or "").strip() or (generic_of(name) or "")
        dosage = (med.get("dosage") or "").strip()
        if dosage == "Not specified":
            dosage = ""
        items.append(
            {
                "medicine": name,
                "generic_name": generic,
                "dosage": dosage,
                "low_confidence": med.get("confidence", "high") != "high",
            }
        )
    return items


def map_search_links(location: str = "") -> Dict[str, str]:
    loc = (location or "").strip()
    q = f"medical shop pharmacy near {loc}" if loc else "medical shop pharmacy near me"
    return {
        "google_maps": f"https://www.google.com/maps/search/?api=1&query={quote_plus(q)}",
        "openstreetmap": f"https://www.openstreetmap.org/search?query={quote_plus('pharmacy ' + loc if loc else 'pharmacy')}",
    }


def _format_reply(result: Dict) -> str:
    checklist = result["checklist"]
    loc = result["location_query"]
    shops = result["nearby_shops"]
    chemists = result["directory_chemists"]
    links = result["links"]
    status = result["live_lookup_status"]

    lines: List[str] = []

    if checklist:
        lines.append("**Medicines to get from the medical shop:**")
        for item in checklist:
            bits = [f"**{item['medicine']}**"]
            if item["dosage"]:
                bits.append(f"({item['dosage']})")
            if item["generic_name"] and item["generic_name"].lower() != item["medicine"].lower():
                bits.append(f"— generic/salt: *{item['generic_name']}*")
            if item["low_confidence"]:
                bits.append("*(verify spelling against prescription)*")
            lines.append("- " + " ".join(bits))
        lines.append("")
    else:
        lines.append(
            "No prescription medicines are loaded yet — analyse and confirm your prescription first "
            "if you want a medicine checklist included.\n"
        )

    if status == "no_location":
        lines.append(
            "Tell me your **area, city, or 6-digit PIN code** (for example: *Madhapur, Hyderabad* or *500081*) "
            "in the location box below or in your next message, and I will list the nearest medical shops."
        )
    elif status == "geocode_failed":
        lines.append(
            f"I could not locate **{loc}** automatically. Try adding the city name or a 6-digit PIN code, "
            f"or open [Google Maps pharmacy search]({links['google_maps']})."
        )
    elif status == "lookup_unavailable":
        lines.append(
            f"Live map lookup is temporarily unavailable for **{loc}**, so use this direct search: "
            f"[Find medical shops near {loc} on Google Maps]({links['google_maps']})."
        )
    elif status == "no_shops_in_radius":
        lines.append(
            f"No pharmacies were tagged on OpenStreetMap within 10 km of **{result['geocoded']['display_name']}**. "
            f"Try [Google Maps pharmacy search]({links['google_maps']}) for local listings."
        )
    elif shops:
        place = result["geocoded"]["display_name"] if result.get("geocoded") else loc
        lines.append(f"**Nearest medical shops near {place}:**")
        for idx, shop in enumerate(shops[:5], start=1):
            tag = " *(larger/24x7/hospital pharmacy — good chance of stocking all items)*" if shop["is_priority_one_stop"] else ""
            addr = f" — {shop['address']}" if shop["address"] else ""
            hrs = f" · Hours: {shop['opening_hours']}" if shop["opening_hours"] else ""
            lines.append(
                f"{idx}. **{shop['name']}** ({shop['distance_km']:.1f} km){tag}{addr}{hrs} · "
                f"[Directions]({shop['maps_url']})"
            )
        lines.append("")
        lines.append(
            "*Note: Map listings cannot guarantee live shelf stock for every brand. Larger hospital or chain pharmacies "
            "above are most likely to carry all items together; ask the chemist using the generic names above if a brand is out of stock.*"
        )

    if chemists:
        lines.append("")
        lines.append("**Medical shops & verified pharmacists in MediScript:**")
        for c in chemists[:3]:
            demo_tag = " [Demo]" if c["is_demo"] else ""
            loc_str = ", ".join(p for p in (c["city"], c["state"]) if p)
            stock_info = ""
            if checklist and c.get("total_stocked"):
                m_cnt = len(c.get("matched_medicines") or [])
                stock_info = f" · **{m_cnt}/{len(checklist)} prescribed medicines in stock**"
                if m_cnt:
                    names = ", ".join(m["stocked_as"] for m in c["matched_medicines"])
                    stock_info += f" ({names})"
            elif c.get("total_stocked"):
                stock_info = f" · {c['total_stocked']} medicines listed in stock"
            lines.append(
                f"- **{c['organization']}** ({c['full_name']}{demo_tag}) — {loc_str} · {c['availability']}{stock_info}"
            )

    return "\n".join(lines)


def find_medical_shops_for_prescription(
    prescription: Optional[dict],
    location: str = "",
    db_path: Optional[str] = None,
) -> Dict:
    """Find nearest medical shops and verified pharmacists for all medicines on a prescription."""
    loc = (location or "").strip()
    checklist = build_medicine_checklist(prescription)
    chemists = find_directory_pharmacies(loc, db_path=db_path, checklist=checklist)
    links = map_search_links(loc)

    geocoded = None
    shops: List[Dict] = []
    if not loc:
        status = "no_location"
    else:
        geocoded = geocode_location(loc)
        if geocoded is None:
            status = "geocode_failed"
        else:
            found = find_nearby_osm_pharmacies(geocoded["lat"], geocoded["lon"], radius_m=5000)
            if found is not None and len(found) < 3:
                wider = find_nearby_osm_pharmacies(geocoded["lat"], geocoded["lon"], radius_m=10000)
                if wider is not None:
                    found = wider
            if found is None:
                status = "lookup_unavailable"
            elif not found:
                status = "no_shops_in_radius"
            else:
                shops = found
                status = "ok"

    result = {
        "location_query": loc,
        "geocoded": geocoded,
        "checklist": checklist,
        "nearby_shops": shops,
        "directory_chemists": chemists,
        "links": links,
        "live_lookup_status": status,
    }
    result["reply_markdown"] = _format_reply(result)
    return result
