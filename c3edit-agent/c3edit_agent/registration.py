"""Estimate and validate affine alignment against the condition image."""

import math
import cv2
import numpy as np


def ecc(source, edited, mask=None):
    gray_s = cv2.cvtColor(source.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
    gray_e = cv2.cvtColor(edited.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
    mask = np.ones(source.shape[:2], bool) if mask is None else mask
    warp = np.eye(2, 3, dtype=np.float32)
    if not mask.any():
        return ({'ecc_status': 'unavailable', 'error': 'empty fitting region'}, edited)
    try:
        cc, warp = cv2.findTransformECC(
            gray_s,
            gray_e,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-06),
            mask.astype(np.uint8) * 255,
            5
        )
        aligned = cv2.warpAffine(
            edited,
            warp,
            (source.shape[1], source.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT
        )
        row = {
            'ecc_status': 'ok',
            'scale_x': float(np.linalg.norm(warp[:, 0])),
            'scale_y': float(np.linalg.norm(warp[:, 1])),
            'tx': float(warp[0, 2]),
            'ty': float(warp[1, 2]),
            'rotation': float(math.degrees(math.atan2(warp[1, 0], warp[0, 0]))),
            'ecc_cc': float(cc),
            'warp_matrix': warp.tolist(),
            'fit_pixels': int(mask.sum())
        }
        return (row, aligned)
    except cv2.error as error:
        return ({'ecc_status': 'failed', 'error': str(error)}, edited)


def features(source, edited):
    detector = cv2.SIFT_create(nfeatures=2500)
    ka, da = detector.detectAndCompute(cv2.cvtColor(source, cv2.COLOR_RGB2GRAY), None)
    kb, db = detector.detectAndCompute(cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None or len(db) < 2:
        return {'status': 'insufficient_features'}
    matches = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.7 * n.distance]
    if len(matches) < 12:
        return {'status': 'insufficient_matches', 'matches': len(matches)}
    a = np.float32([ka[m.queryIdx].pt for m in matches])
    b = np.float32([kb[m.trainIdx].pt for m in matches])
    cv2.setRNGSeed(0)
    matrix, inliers = cv2.estimateAffine2D(
        a,
        b,
        method=cv2.RANSAC,
        ransacReprojThreshold=1.5,
        maxIters=3000,
        confidence=0.99,
        refineIters=10
    )
    if matrix is None:
        return {'status': 'failed', 'matches': len(matches)}
    keep = inliers.ravel().astype(bool)
    err = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1)
    return {
        'status': 'ok',
        'matches': len(matches),
        'inliers': int(keep.sum()),
        'inlier_fraction': float(keep.mean()),
        'inlier_rmse_px': float(np.sqrt(np.mean(err[keep] ** 2))),
        'scale_x': float(np.linalg.norm(matrix[:, 0])),
        'scale_y': float(np.linalg.norm(matrix[:, 1])),
        'tx': float(matrix[0, 2]),
        'ty': float(matrix[1, 2]),
        'warp_matrix': matrix.tolist()
    }


def matrix_parameters(matrix, shape):
    matrix = np.asarray(matrix, dtype=np.float64)
    sx = float(np.linalg.norm(matrix[:, 0]))
    sy = float(np.linalg.norm(matrix[:, 1]))
    shear = float(np.dot(matrix[:, 0], matrix[:, 1]) / max(sx * sy, 1e-12))
    h, w = shape[:2]
    p = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    delta = p @ matrix[:, :2].T + matrix[:, 2] - p
    return {
        'scale_x': sx,
        'scale_y': sy,
        'tx': float(matrix[0, 2]),
        'ty': float(matrix[1, 2]),
        'rotation_deg': math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])),
        'shear': shear,
        'corner_disp_max_px': float(np.linalg.norm(delta, axis=1).max())
    }


def acceptable(matrix, shape, inliers, rmse):
    if matrix is None or not np.isfinite(matrix).all():
        return False
    p = matrix_parameters(matrix, shape)
    return bool(
        np.linalg.det(np.asarray(matrix)[:, :2])
        > 0
        and inliers
        >= 50
        and (rmse is not None)
        and (rmse <= 1.5)
        and (abs(p['scale_x'] - 1) <= 0.02)
        and (abs(p['scale_y'] - 1) <= 0.02)
        and (abs(p['rotation_deg']) <= 0.5)
        and (abs(p['shear']) <= 0.01)
    )


def ecc_feature_support(condition, edited, matrix):
    detector = cv2.SIFT_create(nfeatures=2500)
    ka, da = detector.detectAndCompute(cv2.cvtColor(condition, cv2.COLOR_RGB2GRAY), None)
    kb, db = detector.detectAndCompute(cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None or len(db) < 2:
        return (0, None)
    matches = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.7 * n.distance]
    if not matches:
        return (0, None)
    a = np.array([ka[m.queryIdx].pt for m in matches])
    b = np.array([kb[m.trainIdx].pt for m in matches])
    matrix = np.asarray(matrix)
    errors = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1)
    keep = errors <= 1.5
    return (int(keep.sum()), float(np.sqrt(np.mean(errors[keep] ** 2))) if keep.any() else None)


def register_to_condition(condition, edited):
    if condition.shape != edited.shape:
        raise ValueError('Condition/output native sizes differ')
    attempts = []
    matrix = None
    method = 'identity'
    inliers = 0
    rmse = None
    result = features(condition, edited)
    candidate = np.asarray(
        result['warp_matrix'],
        dtype=np.float32
    ) if result.get('status') == 'ok' else None
    n = result.get('inliers', 0)
    error = result.get('inlier_rmse_px')
    valid = acceptable(candidate, condition.shape, n, error)
    attempts.append({'method': 'sift', 'accepted': valid, 'result': result})
    if valid:
        matrix = candidate
        method = 'sift'
        inliers = n
        rmse = error
    else:
        estimate, _ = ecc(condition, edited)
        candidate = np.asarray(
            estimate['warp_matrix'],
            dtype=np.float32
        ) if estimate.get('ecc_status') == 'ok' else None
        n, error = (
            ecc_feature_support(condition, edited, candidate)
            if candidate is not None
            else (0, None)
        )
        valid = acceptable(candidate, condition.shape, n, error)
        attempts.append(
            {'method': 'ecc', 'accepted': valid, 'inliers': n, 'rmse': error, 'result': estimate}
        )
        if valid:
            matrix = candidate
            method = 'ecc'
            inliers = n
            rmse = error
    if matrix is None:
        matrix = np.eye(2, 3, dtype=np.float32)
        registered = edited.copy()
    else:
        registered = cv2.warpAffine(
            edited,
            matrix,
            (condition.shape[1], condition.shape[0]),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT
        )
    return (
        registered,
        {
            'method': method,
            'inliers': inliers,
            'rmse': rmse,
            **matrix_parameters(matrix, condition.shape),
            'warp_matrix': matrix.tolist(),
            'reg_status': 'identity_fallback' if method == 'identity' else 'registered',
            'attempts': attempts,
            'matrix_direction': 'condition_to_output; applied with WARP_INVERSE_MAP',
            'shear_definition': 'normalized dot product of affine columns',
            'ecc_support_policy': (
                '>=50 SIFT correspondences within 1.5px of the ECC matrix; '
                'otherwise identity'
            )
        }
    )
