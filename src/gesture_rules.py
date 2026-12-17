
"""User-supplied English fingerspelling reference, NOT a validated sign standard.

Contact is approximate in camera XY. H/J motion and S overlap need expert
confirmation. No rule substitutes for a trained model.
"""

HINTS = {
    "A": ("Side", "Back/angled", "Open left; right index touches left thumb tip"),
    "B": ("Inward", "Inward", "Thumb/index circles on both hands, brought together"),
    "C": ("Absent", "Back/angled", "Thumb and index curve into C; other three folded"),
    "D": ("Side", "Back/angled", "Left index upright; right fingers curve against it"),
    "E": ("Palm/angled", "Back", "Right index touches left index fingertip"),
    "F": ("Inward", "Back/angled", "Cross index and middle finger pairs"),
    "G": ("Side", "Side", "Two closed fists; right above left"),
    "H": ("Palm", "Back", "Open hands; right crosses left palm horizontally"),
    "I": ("Palm/angled", "Back", "Right index touches left middle fingertip"),
    "J": ("Palm", "Back", "Right index near left thumb base; movement unconfirmed"),
    "K": ("Side", "Back/angled", "Left index upright; right index bent against it"),

    "L": (
        "Palm",
        "Back",
        "Keep the left hand flat and straight with fingers fully extended. "
        "Place the right index finger against the center of the left palm"
    ),

    "M": ("Palm", "Back", "Right index, middle, ring against left palm"),
    "N": ("Palm", "Back", "Right index and middle together against left palm"),
    "O": ("Palm", "Back", "Right index touches left ring fingertip"),
    "P": ("Side", "Back/angled", "Left index upright; right thumb/index circle near tip"),
    "Q": ("Angled", "Back", "Left thumb/index circle; right index touches circle"),
    "R": ("Palm", "Back", "Hook right index against left palm"),
    "S": ("Palm/angled", "Inward", "Little fingers hook together; exact overlap unconfirmed"),

    "T": (
        "Palm",
        "Back",
        "Keep the left hand open with fingers slightly bent inward toward the palm. "
        "Touch the lower outer edge of the left palm with the right index finger"
    ),

    "U": ("Palm", "Back", "Right index touches left little fingertip"),
    "V": ("Palm", "Back", "Separated right index/middle against left palm"),
    "W": ("Back/angled", "Inward", "Spread and interlock fingers"),
    "X": ("Back/angled", "Back/angled", "Cross both index fingers"),
    "Y": ("Side", "Back", "Left thumb spread; right index touches thumb-index web"),
    "Z": ("Side", "Side/angled", "Left hand vertical and flat; right fingertips horizontal against palm"),
}

VOWEL_TIP = {
    "A": 4,
    "E": 8,
    "I": 12,
    "O": 16,
    "U": 20
}

UNCERTAIN = {"H", "J", "S"}
