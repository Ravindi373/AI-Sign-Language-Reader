
"""Geometry features and bounded soft rule evidence for A-Z gestures.

Distances across hands use image XY coordinates.
Rules support either dominant hand.

Updated L:
- Receiving hand flat with fully extended fingers.
- Active index finger touches either the low outer palm edge near the wrist or the palm center.

Updated T:
- Receiving hand open; fingers may be slightly bent.
- Active index finger touches the middle or upper-middle outer palm edge.
"""

import numpy as np
from functools import lru_cache

from . import config as c
from .gesture_rules import VOWEL_TIP


EPS = 1e-6

FINGERS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20)
)

TIPS = (4, 8, 12, 16, 20)

FINGER_NAMES = (
    "thumb",
    "index",
    "middle",
    "ring",
    "little"
)


# ==================================================
# Mathematical utility functions
# ==================================================

def norm(x):
    return float(np.linalg.norm(x))


def unit(x):
    return x / max(norm(x), EPS)


def clip(x):
    return float(np.clip(x, 0, 1))


def cosine(u, v):
    return float(
        np.clip(np.dot(unit(u), unit(v)), -1, 1)
    )


def extension(q, chain):
    a, b, d, e = q[list(chain)]

    return clip(
        (
            2
            + cosine(b - a, d - b)
            + cosine(d - b, e - d)
        ) / 4
    )


def point_segment(p, a, b):
    t = clip(
        np.dot(p - a, b - a)
        / max(float(np.dot(b - a, b - a)), EPS)
    )

    return norm(p - a - t * (b - a))


def segment_cross(a, b, d, e):

    def cross(u, v):
        return float(u[0] * v[1] - u[1] * v[0])

    u = b - a
    v = e - d
    den = cross(u, v)

    if abs(den) > EPS:
        t = cross(d - a, v) / den
        s = cross(d - a, u) / den

        if 0 <= t <= 1 and 0 <= s <= 1:
            return 1.0

    gap = min(
        point_segment(a, d, e),
        point_segment(b, d, e),
        point_segment(d, a, b),
        point_segment(e, a, b)
    )

    return float(np.exp(-gap / 0.18))


# ==================================================
# Geometry feature names
# ==================================================

@lru_cache(maxsize=1)
def _geometry_names():

    out = []

    for h in ("L", "R"):

        out += [
            f"{h}_extension_{f}"
            for f in FINGER_NAMES
        ]

        out += [
            f"{h}_palm_facing_abs_z",
            f"{h}_palm_signed_z",
            f"{h}_palm_vertical",
            f"{h}_index_vertical",
            f"{h}_thumb_index_gap",
            f"{h}_index_middle_gap",
            f"{h}_middle_ring_gap",
            f"{h}_ring_little_gap"
        ]

    for a, b in (("L", "R"), ("R", "L")):

        out += [
            f"{b}_index_to_{a}_tip_{t}"
            for t in TIPS
        ]

        out += [
            f"{b}_{f}_to_{a}_palm_center"
            for f in FINGER_NAMES
        ]

        out += [
            f"{b}_index_to_{a}_outer_edge",
            f"{b}_index_to_{a}_thumb_base",
            f"{b}_index_to_{a}_thumb_web",
            f"{b}_index_to_{a}_index_axis",
            f"{b}_index_to_{a}_thumb_index_circle",
            f"{b}_wrist_above_{a}_wrist",
            f"{b}_palm_to_{a}_palm",
            f"{b}_index_cross_{a}_index",
            f"{b}_middle_cross_{a}_middle",
            f"{b}_little_to_{a}_little",
            f"{b}_cross_hand_finger_interleave",
            f"{b}_index_to_{a}_palm_u",
            f"{b}_index_to_{a}_palm_v"
        ]

    return tuple(out)


def geometry_names():
    return list(_geometry_names())


# ==================================================
# Advanced geometry feature extraction
# ==================================================

def geometry(raw):

    raw = np.asarray(raw, dtype=np.float32)

    if raw.shape != (128,) or not np.isfinite(raw).all():
        raise ValueError(
            "Expected finite 128-value V2 raw landmarks"
        )

    q = raw[:126].reshape(2, 21, 3).copy()

    present = raw[126:] > .5

    scales = np.array([
        max(
            norm(p[9] - p[0]),
            norm(p[17] - p[5]),
            EPS
        )
        for p in q
    ])

    out = {}

    # Individual hand features

    for i, h in enumerate(("L", "R")):

        if present[i]:
            p = (q[i] - q[i, 0]) / scales[i]
        else:
            p = np.zeros((21, 3))

        n = unit(
            np.cross(
                p[5] - p[0],
                p[17] - p[0]
            )
        )

        if present[i]:
            vals = [
                extension(p, k)
                for k in FINGERS
            ]
        else:
            vals = [0.0] * 5

        vals += [
            abs(float(n[2])),
            float(n[2]),
            abs(float(unit(p[9] - p[0])[1])),
            abs(float(unit(p[8] - p[5])[1]))
        ]

        vals += [
            norm(p[a] - p[b])
            for a, b in zip(TIPS, TIPS[1:])
        ]

        out.update(
            zip(
                _geometry_names()[13 * i:13 * (i + 1)],
                vals
            )
        )

    # Cross-hand geometry features

    for i, j in ((0, 1), (1, 0)):

        a = ("L", "R")[i]
        b = ("L", "R")[j]

        keys = [
            f"{b}_index_to_{a}_tip_{t}"
            for t in TIPS
        ]

        keys += [
            f"{b}_{f}_to_{a}_palm_center"
            for f in FINGER_NAMES
        ]

        keys += [
            f"{b}_{s}"
            for s in (
                f"index_to_{a}_outer_edge",
                f"index_to_{a}_thumb_base",
                f"index_to_{a}_thumb_web",
                f"index_to_{a}_index_axis",
                f"index_to_{a}_thumb_index_circle",
                f"wrist_above_{a}_wrist",
                f"palm_to_{a}_palm",
                f"index_cross_{a}_index",
                f"middle_cross_{a}_middle",
                f"little_to_{a}_little",
                "cross_hand_finger_interleave",
                f"index_to_{a}_palm_u",
                f"index_to_{a}_palm_v"
            )
        ]

        if not present.all():
            out.update(zip(keys, [0.0] * len(keys)))
            out[f"{b}_index_to_{a}_contact_height"] = 0.0
            continue

        p = (
            q[i, :, :2] - q[i, 0, :2]
        ) / scales[i]

        r = (
            q[j, :, :2] - q[i, 0, :2]
        ) / scales[i]

        center = p[[0, 5, 9, 13, 17]].mean(axis=0)

        rc = r[[0, 5, 9, 13, 17]].mean(axis=0)

        tip = r[8]

        # Rule-only contact height: project the pointing fingertip onto
        # the receiving hand's wrist-to-middle-knuckle axis.
        # 0 = wrist height, 1 = middle-finger MCP height.
        # Do not add this to geometry_names(): the trained feature vector
        # remains 72 geometry values (289 static features overall).
        palm_axis = p[9] - p[0]
        out[f"{b}_index_to_{a}_contact_height"] = float(
            np.dot(tip - p[0], palm_axis)
            / max(float(np.dot(palm_axis, palm_axis)), EPS)
        )

        web = (p[2] + p[5]) / 2

        vals = [
            norm(tip - p[t])
            for t in TIPS
        ]

        vals += [
            norm(r[t] - center)
            for t in TIPS
        ]

        vals += [
            point_segment(tip, p[0], p[17]),
            norm(tip - p[1]),
            norm(tip - web),
            point_segment(tip, p[5], p[8]),
            norm(tip - (p[4] + p[8]) / 2),
            float(p[0, 1] - r[0, 1]),
            norm(rc - center),

            segment_cross(
                p[5], p[8],
                r[5], r[8]
            ),

            segment_cross(
                p[9], p[12],
                r[9], r[12]
            ),

            norm(p[20] - r[20])
        ]

        cross = [
            segment_cross(
                p[x], p[x + 3],
                r[y], r[y + 3]
            )
            for x in (5, 9, 13, 17)
            for y in (5, 9, 13, 17)
        ]

        vals += [
            float(np.mean(cross)),

            float(
                np.dot(
                    tip - center,
                    unit(p[5] - p[17])
                )
            ),

            float(
                np.dot(
                    tip - center,
                    unit(p[9] - p[0])
                )
            )
        ]

        out.update(zip(keys, vals))

    return out, present


def geometry_vector(raw):

    values, _ = geometry(raw)

    return np.asarray(
        [values[k] for k in _geometry_names()],
        dtype=np.float32
    )


# ==================================================
# Soft scoring functions
# ==================================================

def near(x, scale=None):

    if scale is None:
        scale = c.RULE_CONTACT_SCALE

    return float(
        np.exp(
            -max(float(x), 0) / max(scale, EPS)
        )
    )


def far(x, scale=.45):
    return 1 - near(x, scale)


def mean(*a):
    return float(np.mean(a))


# ==================================================
# A-Z directional gesture recognition rules
# ==================================================

def directional_rules(g, a, b):

    # a = receiving/non-dominant hand
    # b = active/dominant hand

    def e(h, f):
        return g[f"{h}_extension_{f}"]

    def open4(h):
        return mean(
            *(e(h, f) for f in FINGER_NAMES[1:])
        )

    def folded(h):
        return 1 - open4(h)

    def index_only(h):
        return mean(
            e(h, "index"),
            *(1 - e(h, f) for f in FINGER_NAMES[2:])
        )

    def side(h):
        return 1 - g[f"{h}_palm_facing_abs_z"]

    def face(h):
        return g[f"{h}_palm_facing_abs_z"]

    def circ(h):
        return mean(
            near(g[f"{h}_thumb_index_gap"], .28),
            1 - e(h, "index")
        )

    def d(s):
        return g[f"{b}_{s}"]

    def palm(f):
        return near(
            d(f"{f}_to_{a}_palm_center"),
            .45
        )

    def contact_tip(t):
        return near(
            d(f"index_to_{a}_tip_{t}")
        )

    # ----------------------------------------------
    # Vowels: A, E, I, O, U
    # ----------------------------------------------

    vowels = {}

    for letter, t in VOWEL_TIP.items():

        dist = d(f"index_to_{a}_tip_{t}")

        other = min(
            d(f"index_to_{a}_tip_{x}")
            for x in TIPS
            if x != t
        )

        distinctive = clip(
            .5 + (other - dist) / .55
        )

        vowels[letter] = mean(
            contact_tip(t),
            contact_tip(t),
            distinctive,
            open4(a),
            e(b, "index")
        )

    join = near(
        g[f"{b}_index_middle_gap"],
        .38
    )

    separated = far(
        g[f"{b}_index_middle_gap"],
        .38
    )

    pcontact = near(
        d(f"palm_to_{a}_palm"),
        .60
    )

    flat_horizontal = 1 - g[f"{b}_palm_vertical"]

    left_vertical = g[f"{a}_index_vertical"]

    bent = 1 - e(b, "index")

    # ==============================================
    # UPDATED: L AND T DIFFERENTIATION
    # ==============================================

    # L permits two contact regions: low outer edge or palm center.
    # T permits the middle/upper-middle outer edge.
    receiver_extension = open4(a)
    height = d(f"index_to_{a}_contact_height")
    edge_dist = d(f"index_to_{a}_outer_edge")
    center_dist = d(f"index_to_{a}_palm_center")

    # Wrist-relative height is rotation/scale tolerant in the image plane.
    low_contact = clip((0.43 - height) / 0.28)
    high_contact = clip((height - 0.23) / 0.27)

    outer_contact = near(edge_dist, 0.45)
    outer_side = clip(
        (0.05 - d(f"index_to_{a}_palm_u")) / 0.35
    )

    # Relative proximity helps separate a center touch from a side touch.
    center_preference = clip(
        (edge_dist - center_dist + 0.06) / 0.22
    )
    edge_preference = clip(
        (center_dist - edge_dist + 0.06) / 0.22
    )

    # L: either region is sufficient; neither must satisfy both.
    lower_edge_match = low_contact * mean(outer_contact, outer_side)
    palm_center_match = near(center_dist, 0.30) * center_preference
    l_contact = max(lower_edge_match, palm_center_match)

    # T: specifically a higher contact on the outer edge, not palm center.
    t_contact = high_contact * mean(outer_contact, outer_side) * edge_preference

    # ==============================================
    # Letter-specific rules
    # ==============================================

    rules = dict(vowels)

    rules.update({

        # B: Two thumb-index circles

        "B": mean(
            circ(a),
            circ(b),
            pcontact
        ),

        # D: Upright index and curved fingers

        "D": mean(
            left_vertical,
            e(a, "index"),
            near(d(f"index_to_{a}_index_axis"), .35),
            mean(
                1 - e(b, "middle"),
                1 - e(b, "ring")
            ),
            side(a)
        ),

        # F: Crossed index and middle fingers

        "F": mean(
            e(a, "index"),
            e(a, "middle"),
            e(b, "index"),
            e(b, "middle"),
            d(f"index_cross_{a}_index"),
            d(f"middle_cross_{a}_middle")
        ),

        # G: Two closed fists

        "G": mean(
            folded(a),
            folded(b),
            pcontact,
            clip(.5 + d(f"wrist_above_{a}_wrist")),
            side(a)
        ),

        # H: Open hands crossing horizontally

        "H": mean(
            open4(a),
            open4(b),
            flat_horizontal,
            pcontact,
            face(a)
        ),

        # J: Index near thumb base

        "J": mean(
            open4(a),
            e(b, "index"),
            near(d(f"index_to_{a}_thumb_base"), .40),
            face(a)
        ),

        # K: Bent index against upright index

        "K": mean(
            left_vertical,
            e(a, "index"),
            bent,
            near(d(f"index_to_{a}_index_axis"), .30)
        ),

        # ==========================================
        # UPDATED L
        # Fully extended receiving-hand fingers
        # Active index near wrist on outer palm edge OR at palm center
        # ==========================================

        "L": mean(
            l_contact, l_contact, l_contact, l_contact, l_contact,
            index_only(b),
            receiver_extension,
            face(a)
        ),

        # M: Three fingers against palm

        "M": mean(
            e(b, "index"),
            e(b, "middle"),
            e(b, "ring"),
            1 - e(b, "little"),
            palm("index"),
            palm("middle"),
            palm("ring")
        ),

        # N: Two joined fingers against palm

        "N": mean(
            e(b, "index"),
            e(b, "middle"),
            1 - e(b, "ring"),
            1 - e(b, "little"),
            join,
            join,
            palm("index"),
            palm("middle")
        ),

        # P: Circle near upright index tip

        "P": mean(
            left_vertical,
            e(a, "index"),
            circ(b),
            contact_tip(8)
        ),

        # Q: Index touches thumb-index circle

        "Q": mean(
            circ(a),
            e(b, "index"),
            near(
                d(f"index_to_{a}_thumb_index_circle"),
                .32
            )
        ),

        # R: Hooked index against palm

        "R": mean(
            bent,
            bent,
            1 - e(b, "middle"),
            palm("index"),
            open4(a)
        ),

        # S: Hooked little fingers

        "S": mean(
            near(d(f"little_to_{a}_little"), .30),
            1 - e(a, "little"),
            1 - e(b, "little"),
            pcontact
        ),

        # ==========================================
        # UPDATED T
        # Open receiving-hand fingers
        # Active index at mid or upper-middle outer palm edge
        # ==========================================

        "T": mean(
            t_contact, t_contact, t_contact, t_contact, t_contact,
            index_only(b),
            receiver_extension,
            face(a)
        ),

        # V: Two separated fingers against palm

        "V": mean(
            e(b, "index"),
            e(b, "middle"),
            1 - e(b, "ring"),
            1 - e(b, "little"),
            separated,
            separated,
            palm("index"),
            palm("middle")
        ),

        # W: Interlocked fingers

        "W": mean(
            open4(a),
            open4(b),
            pcontact,
            d("cross_hand_finger_interleave") * 2
        ),

        # X: Crossed index fingers

        "X": mean(
            index_only(a),
            index_only(b),
            d(f"index_cross_{a}_index"),
            d(f"index_cross_{a}_index")
        ),

        # Y: Index touches thumb-index web

        "Y": mean(
            far(g[f"{a}_thumb_index_gap"], .45),
            e(b, "index"),
            near(d(f"index_to_{a}_thumb_web"), .30)
        ),

        # Z: Vertical hand and horizontal hand

        "Z": mean(
            open4(a),
            g[f"{a}_palm_vertical"],
            flat_horizontal,
            pcontact,
            side(a)
        )
    })

    return rules


# ==================================================
# Rule scores
# Required by train.py and predict.py
# ==================================================

def rule_scores(raw, classes, mode="static"):

    if mode == "dynamic":

        seq = np.asarray(raw)

        scores = np.stack([
            rule_scores(r, classes, "static")
            for r in seq
        ])

        # Pose evidence across the sequence.
        # TCN remains responsible for temporal motion.

        return np.quantile(
            scores,
            .75,
            axis=0
        ).astype(np.float32)

    g, present = geometry(raw)

    scores = {}

    # Single-handed gesture: C

    if present.sum() == 1:

        h = "L" if present[0] else "R"

        gap = g[f"{h}_thumb_index_gap"]

        scores["C"] = mean(
            1 - g[f"{h}_extension_index"],

            near(abs(gap - .65), .45),

            *(
                1 - g[f"{h}_extension_{f}"]
                for f in ("middle", "ring", "little")
            )
        )

    # Two-handed gestures

    elif present.all():

        lr = directional_rules(g, "L", "R")

        rl = directional_rules(g, "R", "L")

        # Support either dominant hand.

        scores = {
            k: max(lr[k], rl[k])
            for k in lr
        }

    # UNKNOWN and unsupported labels remain neutral.

    return np.asarray(
        [
            clip(scores.get(k, .5))
            for k in classes
        ],
        dtype=np.float32
    )


# ==================================================
# Hybrid AI and rule-based prediction fusion
# ==================================================

def fuse(probabilities, evidence, classes, weight):

    """Bounded re-ranking of plausible AI predictions.

    Preserves UNKNOWN when it is the original winner.
    Rules cannot promote an ineligible AI label.
    """

    p = np.asarray(
        probabilities,
        dtype=np.float64
    )

    e = np.asarray(
        evidence,
        dtype=np.float64
    )

    if (
        p.shape != e.shape
        or p.ndim != 1
        or len(p) != len(classes)
    ):
        raise ValueError(
            "Mismatched model and rule scores"
        )

    if (
        weight <= 0
        or classes[int(p.argmax())] == c.UNKNOWN
    ):
        return p.copy()

    eligible = (
        (p >= c.RULE_MIN_AI)
        & ((p.max() - p) <= c.RULE_MAX_AI_GAP)
    )

    eligible &= np.array([
        k != c.UNKNOWN
        for k in classes
    ])

    if eligible.sum() < 2:
        return p.copy()

    adjusted = p.copy()

    adjusted[eligible] *= np.exp(
        weight * np.clip(
            e[eligible] - .5,
            -.5,
            .5
        )
    )

    adjusted[eligible] *= (
        p[eligible].sum()
        / adjusted[eligible].sum()
    )

    winner = int(adjusted.argmax())

    if (
        not eligible[winner]
        and classes[winner] != c.UNKNOWN
    ):
        return p.copy()

    return adjusted


# ==================================================
# Select best rule weight using validation data
# ==================================================

def choose_weight(probs, evidence, classes, y):

    from sklearn.metrics import f1_score

    labels = np.asarray(classes)

    best = 0.0

    best_score = -1.0

    for w in c.RULE_WEIGHT_GRID:

        pred = labels[
            np.asarray([
                fuse(
                    p,
                    r,
                    classes,
                    w
                ).argmax()

                for p, r in zip(probs, evidence)
            ])
        ]

        score = f1_score(
            y,
            pred,
            labels=classes,
            average="macro",
            zero_division=0
        )

        if score > best_score + 1e-9:

            best = float(w)

            best_score = float(score)

    return best, best_score
