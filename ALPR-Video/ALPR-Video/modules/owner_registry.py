DEMO_OWNER_DATA = [
    ("AHY2633", "Demo Owner A"),
    ("PSE4061", "Demo Owner B"),
    ("QAA3758Q", "Demo Owner C"),
    ("WVL9535", "Demo Owner D"),
    ("WWJ9398", "Demo Owner E"),
    ("NBM1844", "Demo Owner F"),
    ("TDC5909", "Demo Owner G"),
    ("MBP2911", "Demo Owner H"),
    ("BLM7205", "Demo Owner I"),
]


def normalize_plate(plate):
    return "".join(ch for ch in plate.upper() if ch.isalnum())


def verify_owner(plate):
    normalized = normalize_plate(plate)
    for registered_plate, owner in DEMO_OWNER_DATA:
        if normalized == normalize_plate(registered_plate):
            return {"matched": True, "owner": owner}
    return {"matched": False, "owner": None}
