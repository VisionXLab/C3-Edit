"""Construct edit masks and apply the fixed image compositing operations."""

import math
import cv2
import numpy as np
from scipy import ndimage


def morph(mask, radius, erode=False):
    radius = int(radius)
    if radius <= 0:
        return mask.copy().astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    fn = cv2.erode if erode else cv2.dilate
    return fn(mask.astype(np.uint8), kernel).astype(bool)


def fill_components(mask):
    mask = np.asarray(mask, bool)
    labels, count = ndimage.label(mask)
    result = mask.copy()
    for label, slices in enumerate(ndimage.find_objects(labels), 1):
        if slices is None:
            continue
        component = labels[slices] == label
        filled = ndimage.binary_fill_holes(np.pad(component, 1))[1:-1, 1:-1]
        result[slices] |= filled
    return (result, int(np.count_nonzero(result & ~mask)))


def corrected_box_mask(source_mask, edited_mask, box, shape):
    x1, y1, x2, y2 = box
    rectangle = np.zeros(shape, bool)
    rectangle[y1:y2 + 1, x1:x2 + 1] = True
    raw = (source_mask | edited_mask) & rectangle
    filled, holes = fill_components(raw)
    area = int(rectangle.sum())
    raw_ratio = int(raw.sum()) / area
    filled_ratio = int(filled.sum()) / area
    fallback = filled_ratio < 0.35
    return (
        rectangle if fallback else filled,
        {
            'sam_area_fraction': raw_ratio,
            'filled_area_fraction': filled_ratio,
            'hole_filled': holes > 0,
            'filled_pixels': holes,
            'box_fallback': fallback,
            'box_pixels': area,
            'connectivity': 4
        }
    )


def feather_composite(source, edited, mask):
    short = min(mask.shape)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.005 * short)
    core = morph(mask, round(0.005 * short), erode=True)
    alpha[core] = 1
    result = (
        alpha[..., None]
        * edited.astype(np.float32)
        + (1 - alpha[..., None])
        * source.astype(np.float32)
    )
    return (np.clip(np.rint(result), 0, 255).astype(np.uint8), alpha)


def change_support(source, edited, boxes):
    h, w = source.shape[:2]
    short = min(h, w)
    z = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        px = math.ceil(max(0.15 * (x2 - x1 + 1), 0.01 * short))
        py = math.ceil(max(0.15 * (y2 - y1 + 1), 0.01 * short))
        z[max(0, y1 - py):min(h, y2 + py + 1), max(0, x1 - px):min(w, x2 + px + 1)] = True
    s = cv2.cvtColor(source.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    e = cv2.cvtColor(edited.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    s = cv2.GaussianBlur(s, (0, 0), 0.003 * short)
    e = cv2.GaussianBlur(e, (0, 0), 0.003 * short)
    delta = np.linalg.norm(s - e, axis=2)
    outside = ~z
    values = delta[outside] if outside.sum() >= 0.05 * h * w else delta.ravel()
    n = float(np.percentile(values, 95))
    tau = max(10.0, 1.5 * n)
    changed = (delta > tau) & z
    ro = round(0.002 * short)
    rc = round(0.005 * short)
    changed = morph(morph(changed, ro, erode=True), ro)
    changed = morph(morph(changed, rc), rc, erode=True)
    changed, _ = fill_components(changed)
    labels, count = ndimage.label(changed)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= 0.0002 * h * w
    keep[0] = False
    changed = keep[labels]
    return (
        changed,
        z,
        {
            'noise_p95': n,
            'tau': tau,
            'noise_region': 'outside_Z' if outside.sum() >= 0.05 * h * w else 'all',
            'area_change': float(changed.mean()),
            'area_Z': float(z.mean())
        }
    )


def guided_filter(I, p, r, eps):
    mean = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mI, mp = (mean(I), mean(p))
    a = (mean(I * p) - mI * mp) / (mean(I * I) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def detail_transfer(S_rgb_u8, X_rgb_u8):
    short = min(S_rgb_u8.shape[:2])
    r, eps, delta = (max(2, round(0.015 * short)), 0.001, 0.01)
    S = cv2.cvtColor(S_rgb_u8.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    X = cv2.cvtColor(X_rgb_u8.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    Ls, Lx = (S[..., 0] / 100, X[..., 0] / 100)
    base_s = guided_filter(Ls, Ls, r, eps)
    base_x = guided_filter(Lx, Lx, r, eps)
    L = np.clip(base_x * (Ls + delta) / (base_s + delta), 0, 1) * 100
    out = np.empty_like(X)
    out[..., 0] = L
    for c in (1, 2):
        gs = guided_filter(Ls, S[..., c], r, eps)
        gx = guided_filter(Lx, X[..., c], r, eps)
        out[..., c] = gx + (S[..., c] - gs)
    rgb_result = cv2.cvtColor(out, cv2.COLOR_Lab2RGB)
    return (np.clip(rgb_result, 0, 1) * 255 + 0.5).astype(np.uint8)


def _pixel(box, shape):
    h, w = shape[:2]
    y1, x1, y2, x2 = box
    pixel = [
        max(0, min(w - 1, round(x1 * w / 1000))),
        max(0, min(h - 1, round(y1 * h / 1000))),
        max(0, min(w - 1, round(x2 * w / 1000))),
        max(0, min(h - 1, round(y2 * h / 1000)))
    ]
    if pixel[2] <= pixel[0] or pixel[3] <= pixel[1]:
        raise RuntimeError(f'Degenerate box: {box}')
    return pixel


def _rect(box, shape):
    x1, y1, x2, y2 = box
    out = np.zeros(shape[:2], bool)
    out[y1:y2 + 1, x1:x2 + 1] = True
    return out


def _components(parts, shape):
    result = np.zeros(shape[:2], bool)
    fallbacks = 0
    for segmented, box in parts:
        rect = _rect(box, shape)
        portion, _ = fill_components(segmented & rect)
        fallback = portion.sum() < 0.35 * rect.sum()
        result |= rect if fallback else portion
        fallbacks += int(fallback)
    return (result, fallbacks)


def local_masks(source, edited, edits, segmenter):
    shape = source.shape
    source_ops, edited_ops, refs = ([], [], [])
    index = 0
    for edit in edits:
        if edit['category'] not in ('ATTRIBUTE', 'GEOMETRIC'):
            continue
        original = edit['target_boxes']
        results = edit['result_boxes'] or original
        group = []
        for array, boxes, ops in ((source, original, source_ops), (edited, results, edited_ops)):
            side = 'source' if array is source else 'edited'
            for box in boxes:
                index += 1
                ops.append({'operation_idx': index, 'status': 'found', 'boxes': [{'box_2d': box}]})
                group.append((side, index, _pixel(box, shape)))
        refs.append((edit, group))
    sm = segmenter.segment_operations(source, source_ops) if source_ops else {}
    em = segmenter.segment_operations(edited, edited_ops) if edited_ops else {}
    attr = np.zeros(shape[:2], bool)
    geom = attr.copy()
    old_all = attr.copy()
    stats = []
    short = min(shape[:2])
    for edit, group in refs:
        parts = [((sm if side == 'source' else em)[idx], box) for side, idx, box in group]
        sam, fallback = _components(parts, shape)
        boxes = [box for _, _, box in group]
        if edit['category'] == 'GEOMETRIC':
            changed, _, _ = change_support(source, edited, boxes)
            part = morph(sam | changed, round(0.02 * short))
            geom |= part
            old_all |= part
        else:
            part = morph(sam, round(0.01 * short))
            attr |= part
            changed, _, _ = change_support(source, edited, boxes)
            old_all |= morph(sam | changed, round(0.02 * short))
        stats.append(
            {
                'id': str(edit['id']),
                'category': edit['category'],
                'fallback_box_count': fallback,
                'area': float(part.mean())
            }
        )
    return (attr, geom, old_all, stats)


def repair_composite(current, generated, mask):
    result, alpha = feather_composite(current, generated, mask)
    support = morph(mask, round(0.01 * min(mask.shape)))
    result[~support] = current[~support]
    return (result, alpha)
