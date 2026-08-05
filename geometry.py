import numpy as np

def xy(hand, idx, w, h):

    lm = hand.landmark[idx]

    return np.array([
        lm.x*w,
        lm.y*h
    ],dtype=np.float32)


def build_dynamic_rect(left,right,w,h):

    li = xy(left,8,w,h)
    ri = xy(right,8,w,h)

    lt = xy(left,4,w,h)
    rt = xy(right,4,w,h)

    return np.array([
        li,
        ri,
        rt,
        lt
    ],dtype=np.float32)