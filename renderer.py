import cv2

def draw_dynamic_rect(frame, pts):

    pts = pts.astype(int)

    cv2.polylines(
        frame,
        [pts],
        True,
        (255,0,0),
        1,
        cv2.LINE_AA
    )

    return frame