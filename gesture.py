import math

# ===========================
# Utility
# ===========================

def distance(a, b):
    return math.hypot(
        a.x - b.x,
        a.y - b.y
    )


# ===========================
# Finger Extension Score
# ===========================

def finger_score(hand, tip):

    wrist = hand.landmark[0]

    return distance(
        wrist,
        hand.landmark[tip]
    )


# ===========================
# Anchor Detection
# ===========================

def is_point(hand):

    index = finger_score(hand, 8)
    middle = finger_score(hand, 12)
    ring = finger_score(hand, 16)
    pinky = finger_score(hand, 20)

    # telunjuk harus paling panjang
    dominant = (
        index > middle + 0.03 and
        index > ring + 0.03 and
        index > pinky + 0.03
    )

    # jari lain tidak terlalu terbuka
    folded = (
        middle < index * 0.90 and
        ring < index * 0.90 and
        pinky < index * 0.90
    )

    return dominant and folded


def is_v(hand):

    index = finger_score(hand, 8)
    middle = finger_score(hand, 12)
    ring = finger_score(hand, 16)
    pinky = finger_score(hand, 20)

    return (
        abs(index - middle) < 0.05 and
        ring < index * 0.90 and
        pinky < index * 0.90
    )