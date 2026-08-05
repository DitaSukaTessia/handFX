import cv2
import numpy as np

# =====================================
# Mask
# =====================================

def create_mask(frame, quad):

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    cv2.fillPoly(
        mask,
        [quad.astype(np.int32)],
        255
    )

    return mask


def apply_effect(frame, effected, mask):

    result = frame.copy()

    result[mask > 0] = effected[mask > 0]

    return result


# =====================================
# Original
# =====================================

def original(frame, quad):
    return frame


# =====================================
# Thermal
# =====================================

def thermal(frame, quad):

    mask = create_mask(frame, quad)

    thermal = cv2.applyColorMap(
        frame,
        cv2.COLORMAP_JET
    )

    # Intensity
    thermal = cv2.convertScaleAbs(
        thermal,
        alpha=2.0,   # Contrast
        beta=30      # Brightness
    )

    return apply_effect(frame, thermal, mask)


# =====================================
# Blur
# =====================================

def blur(frame, quad):

    mask = create_mask(frame, quad)

    blurred = cv2.GaussianBlur(
        frame,
        (31,31),
        0
    )

    blurred = cv2.convertScaleAbs(
        blurred,
        alpha=1.2,
        beta=10
    )

    return apply_effect(frame, blurred, mask)


# =====================================
# Edge
# =====================================

def edge(frame, quad):

    mask = create_mask(frame, quad)

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edges = cv2.cvtColor(
        edges,
        cv2.COLOR_GRAY2BGR
    )

    edges = cv2.convertScaleAbs(
        edges,
        alpha=2.2,
        beta=0
    )

    return apply_effect(frame, edges, mask)


# =====================================
# Sharpen
# =====================================

def sharpen(frame, quad):

    mask = create_mask(frame, quad)

    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    sharp = cv2.filter2D(
        frame,
        -1,
        kernel
    )

    sharp = cv2.convertScaleAbs(
        sharp,
        alpha=1.4,
        beta=10
    )

    return apply_effect(frame, sharp, mask)


# =====================================
# Invert
# =====================================

def invert(frame, quad):

    mask = create_mask(frame, quad)

    inv = cv2.bitwise_not(frame)

    inv = cv2.convertScaleAbs(
        inv,
        alpha=1.3,
        beta=15
    )

    return apply_effect(frame, inv, mask)

# =====================================
# B&W
# =====================================

def bw(frame, quad):

    mask = create_mask(frame, quad)

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.convertScaleAbs(
        gray,
        alpha=1.5,
        beta=20
    )

    bw = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2BGR
    )

    return apply_effect(frame, bw, mask)