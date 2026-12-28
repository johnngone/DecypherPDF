"""Visual rescan suggestions for a revision of a document."""

from contextlib import ExitStack
from hashlib import sha256

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image

from . import editions as ed
from .plates import register


def scan_image(page):
    scale = min(1, 1050 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def page_signature(image):
    gray = np.asarray(image)
    height, width = gray.shape
    gray = gray[height // 20 : height - height // 20, width // 20 : width - width // 20]
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    strokes = cv2.subtract(background, gray)
    y, x = np.where(strokes >= 25)
    if len(x) < max(100, strokes.size * 0.002):
        return np.zeros((64, 64), np.float32)
    left, right = np.percentile(x, [2, 98]).astype(int)
    top, bottom = np.percentile(y, [2, 98]).astype(int)
    reduced = cv2.resize(strokes[top : bottom + 1, left : right + 1], (64, 64),
                         interpolation=cv2.INTER_AREA)
    ink = cv2.GaussianBlur(reduced.astype(np.float32), (5, 5), 1)
    ink -= ink.mean()
    return ink / max(1e-6, float(np.linalg.norm(ink)))


def compare_pages(query, signatures):
    reference = page_signature(query)
    variants = np.stack([np.rot90(reference, -turn).ravel() for turn in range(4)])
    scores = signatures @ variants.T
    best = scores.max(axis=1)
    return best, scores.argmax(axis=1) * 90


def registration(first, second):
    try:
        matrix = register(first, second, min_agreement=0.72, require_extension=False)
    except (ValueError, cv2.error):
        return None
    angle = np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))
    return (round(angle / 90) * 90) % 360


def suggest(root, state, job, source):
    rows = ed.current(state)["rows"]
    results = []
    cache = root / "rescan-index"
    cache.mkdir(exist_ok=True)
    with ExitStack() as stack:
        incoming = stack.enter_context(fitz.open(source))
        if incoming.needs_pass or not 1 <= len(incoming) <= 20:
            raise ValueError("Match up to 20 pages in an unlocked rescan file.")
        documents = {}
        stamps = {}

        def image(row):
            path = ed.asset(root, job, row)
            if path not in documents:
                documents[path] = stack.enter_context(fitz.open(path))
            page = documents[path][row["index"]]
            page.set_rotation(row["turn"])
            return scan_image(page)

        def fingerprint(row):
            path = ed.asset(root, job, row)
            if path not in stamps:
                stat = path.stat()
                stamps[path] = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
            identity = f"1:{stamps[path]}:{row['index']}:{row['turn']}"
            file = cache / (sha256(identity.encode()).hexdigest() + ".npy")
            try:
                saved = np.load(file, allow_pickle=False)
                if saved.shape == (64, 64) and saved.dtype == np.float32:
                    return saved
            except (OSError, ValueError):
                pass
            pixels = page_signature(image(row))
            temp = cache / (ed.uid() + ".npy")
            try:
                np.save(temp, pixels, allow_pickle=False)
                temp.replace(file)
            finally:
                temp.unlink(missing_ok=True)
            return pixels

        fingerprints = np.stack([fingerprint(row).ravel() for row in rows])
        for index, page in enumerate(incoming, 1):
            query = scan_image(page)
            scores, turns = compare_pages(query, fingerprints)
            order = np.argsort(scores)[::-1][:4]
            candidates = []
            for rank, i in enumerate(order):
                similarity = float(scores[i])
                if similarity < 0.48:
                    continue
                rival = max((float(scores[j]) for j in order if j != i), default=0)
                if rank == 0 and similarity >= 0.89 and similarity - rival >= 0.085:
                    turn, evidence = int(turns[i]), "Matching page layout"
                else:
                    turn = registration(image(rows[i]), query)
                    if turn is None and similarity < 0.76:
                        continue
                    evidence = "Shared printed detail" if turn is not None else "Similar page layout"
                if turn is None:
                    turn = int(turns[i])
                candidates.append(dict(page=int(i) + 1, turn=turn, evidence=evidence,
                                       score=round(similarity, 3)))
            # Prefer a verified registration to a high thumbnail score on a similar form.
            candidates.sort(key=lambda c: c["evidence"] == "Similar page layout")
            ambiguous = len(candidates) > 1 and (
                candidates[1]["evidence"] != "Similar page layout"
                or candidates[0]["score"] - candidates[1]["score"] < 0.085
            )
            results.append(dict(scan=index, candidates=candidates, ambiguous=ambiguous))
    return results
