"""
User-supplied English fingerspelling reference.

Contact positions are approximate in camera XY.
H/J movement and S finger overlap need expert confirmation.
No rule substitutes for a trained AI model.
"""

HINTS = {

    "A": (
        "Side",
        "Back/angled",
        "Open left hand; right index touches left thumb tip"
    ),

    "B": (
        "Inward",
        "Inward",
        "Form thumb-index circles on both hands and bring them together"
    ),

    "C": (
        "Absent",
        "Back/angled",
        "Thumb and index curve into C; other three fingers folded"
    ),

    "D": (
        "Side",
        "Back/angled",
        "Left index upright; right fingers curve against it"
    ),

    "E": (
        "Palm/angled",
        "Back",
        "Right index touches left index fingertip"
    ),

    "F": (
        "Inward",
        "Back/angled",
        "Extend index and middle fingers of both hands and cross the pairs"
    ),

    "G": (
        "Side",
        "Side",
        "Two closed fists; right fist above left fist"
    ),

    "H": (
        "Palm",
        "Back",
        "Open hands; right hand crosses left palm horizontally"
    ),

    "I": (
        "Palm/angled",
        "Back",
        "Right index touches left middle fingertip"
    ),

    "J": (
        "Palm",
        "Back",
        "Right index near left thumb base; movement unconfirmed"
    ),

    "K": (
        "Side",
        "Back/angled",
        "Left index upright; right index bent against it"
    ),

    # ==========================================
    # UPDATED L
    # ==========================================

    "L": (
        "Palm",
        "Back",
        "Keep the left hand flat and straight with fingers fully extended. "
        "Extend the left thumb outward. "
        "Extend the right index finger and fold the remaining fingers. "
        "Touch either the lower outer edge of the left palm near the wrist "
        "or the center of the left palm"
    ),

    "M": (
        "Palm",
        "Back",
        "Right index, middle and ring fingers against left palm"
    ),

    "N": (
        "Palm",
        "Back",
        "Right index and middle fingers together against left palm"
    ),

    "O": (
        "Palm",
        "Back",
        "Right index touches left ring fingertip"
    ),

    "P": (
        "Side",
        "Back/angled",
        "Left index upright; right thumb-index circle near its tip"
    ),

    "Q": (
        "Angled",
        "Back",
        "Left thumb-index circle; right index touches the circle"
    ),

    "R": (
        "Palm",
        "Back",
        "Hook the right index finger against the left palm"
    ),

    "S": (
        "Palm/angled",
        "Inward",
        "Little fingers hook together; exact overlap unconfirmed"
    ),

    # ==========================================
    # UPDATED T
    # ==========================================

    "T": (
        "Palm",
        "Back",
        "Keep the left hand open with fingers straight or slightly bent inward. "
        "Extend the left thumb outward. "
        "Extend the right index finger and fold the remaining fingers. "
        "Touch the middle or slightly above the middle of the outer "
        "little-finger-side edge of the left palm"
    ),

    "U": (
        "Palm",
        "Back",
        "Right index touches left little fingertip"
    ),

    "V": (
        "Palm",
        "Back",
        "Separated right index and middle fingers against left palm"
    ),

    "W": (
        "Back/angled",
        "Inward",
        "Spread and interlock the fingers of both hands"
    ),

    "X": (
        "Back/angled",
        "Back/angled",
        "Extend and cross both index fingers"
    ),

    "Y": (
        "Side",
        "Back",
        "Left thumb spread; right index touches the thumb-index web"
    ),

    "Z": (
        "Side",
        "Side/angled",
        "Left hand vertical and flat; right fingertips horizontal against palm"
    ),
}


# ==============================================
# MEDIAPIPE VOWEL CONTACT LANDMARKS
# ==============================================

VOWEL_TIP = {
    "A": 4,     # Thumb
    "E": 8,     # Index finger
    "I": 12,    # Middle finger
    "O": 16,    # Ring finger
    "U": 20     # Little finger
}


# ==============================================
# GESTURES REQUIRING FURTHER CONFIRMATION
# ==============================================

UNCERTAIN = {"H", "J", "S"}