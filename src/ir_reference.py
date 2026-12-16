"""Polygon overlaps used to prepare and apply the historical IR reference."""

import numpy as np
import shapely


LABELS = ("hotspot", "solar_panel")


def _polygons(outlines):
    polygons = np.array([shapely.Polygon(points) for points in outlines], dtype=object)
    invalid = ~shapely.is_valid(polygons)
    polygons[invalid] = shapely.buffer(polygons[invalid], 0)
    return polygons


def _overlaps(queries, targets):
    i, j = shapely.STRtree(targets).query(queries)
    intersection = shapely.area(shapely.intersection(queries[i], targets[j]))
    union = shapely.area(queries)[i] + shapely.area(targets)[j] - intersection
    valid = union > 0
    return i[valid], j[valid], np.clip(intersection[valid] / union[valid], 0, 1)


def historical_scores(quads, objects):
    panels = _polygons(quads)
    scores = np.zeros((len(panels), len(LABELS)))
    for column, label in enumerate(LABELS):
        targets = _polygons([obj["points"] for obj in objects if obj["label"] == label])
        indices, _, ious = _overlaps(panels, targets)
        np.maximum.at(scores[:, column], indices, ious)
    return scores


def read_scores(frame, count, key):
    rows = frame["max_iou"]
    scores = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, len(LABELS)))
    if scores.shape != (count, len(LABELS)) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError(f"{key}: invalid rows in the IR reference")
    return scores


def transfer_scores(quads, anchors, scores, threshold):
    """Give each module the scores of its best-overlapping anchor (IoU >= threshold)."""
    indices, candidates, ious = _overlaps(_polygons(quads), _polygons(anchors))
    result = np.zeros((len(quads), len(LABELS)))
    best = np.full(len(quads), -1, dtype=int)
    best_iou = np.zeros(len(quads))
    for index, candidate, iou in zip(indices, candidates, ious):
        if iou >= threshold and (iou > best_iou[index] or
                                 (iou == best_iou[index] and candidate < best[index])):
            best[index] = candidate
            best_iou[index] = iou
    matched = best >= 0
    result[matched] = scores[best[matched]]
    return result
