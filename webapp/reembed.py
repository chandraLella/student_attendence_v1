"""
reembed.py - one-off migration after a face-model change.

Recomputes every enrolled student's embeddings with the current model from the enrollment
face crops already stored under data/enroll/, so nobody has to re-upload enrollment zips.

    python -m webapp.reembed            # only views made by an older model (default)
    python -m webapp.reembed --all      # every view, e.g. after changing ENROLL_LOWRES

Run it with the web server stopped (or idle). Attendance history is not touched.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np

from .config import DATA_DIR, MODEL_PACK
from .database import audit, db, emb_to_blob, get_settings, init_db, now_iso, rows
from .vision import VIEWS, detect_main_face, engine, flag_duplicates, load_image, save_jpg

log = logging.getLogger("reembed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="re-embed every view, not only stale ones")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    init_db()
    s = get_settings()
    with db() as con:
        where = "" if args.all else "WHERE v.model IS NULL OR v.model != ?"
        todo = rows(con.execute(
            f"SELECT v.id, v.student_id, v.view, v.crop_path, v.aligned_path, st.roll "
            f"FROM student_views v JOIN students st ON st.id = v.student_id {where} ORDER BY st.roll, v.view",
            () if args.all else (MODEL_PACK,)))
    if not todo:
        log.info("Nothing to do: every enrolled view already uses %s.", MODEL_PACK)
        return

    eng = engine()
    done, failed, touched = 0, [], set()
    for i, v in enumerate(todo, 1):
        touched.add(v["student_id"])
        crop = DATA_DIR / (v["crop_path"] or "")
        face = img = None
        if v["crop_path"] and crop.exists():
            img = load_image(str(crop))
            face = detect_main_face(eng, img)
        with db() as con:
            if face is None:
                failed.append(f"{v['roll']}/{v['view']}")
                con.execute("DELETE FROM student_views WHERE id=?", (v["id"],))
                continue
            eng.align(img, [face])
            eng.embed([face], flip_tta=True)
            tpl = eng.enroll_templates(face, flip_tta=True)
            if v["aligned_path"]:
                save_jpg(str(DATA_DIR / v["aligned_path"]), face.aligned)
            con.execute("UPDATE student_views SET embedding=?, det_score=?, blur=?, face_px=?, yaw=?, model=? WHERE id=?",
                        (emb_to_blob(tpl), face.score, face.blur, face.face_px, face.yaw, MODEL_PACK, v["id"]))
        done += 1
        if i % 25 == 0 or i == len(todo):
            log.info("%d/%d views re-embedded", i, len(todo))

    # per-student summary fields, same rules as enrollment
    with db() as con:
        for sid in touched:
            vw = rows(con.execute("SELECT view, embedding, blur FROM student_views WHERE student_id=? AND model=?",
                                  (sid, MODEL_PACK)))
            core = {x["view"] for x in vw} & set(VIEWS)
            issues = [f"{f.split('/', 1)[1]}: no face detected (re-embed)" for f in failed
                      if f.split("/", 1)[0] == con.execute("SELECT roll FROM students WHERE id=?", (sid,)).fetchone()[0]]
            if vw and min(x["blur"] for x in vw) < s["warn_blur"]:
                issues.append("low sharpness in an enroll image")
            status = "OK" if len(core) == 3 and not issues else ("PARTIAL" if vw else "FAILED")
            mean = None
            if vw:
                m = np.mean([np.frombuffer(x["embedding"], np.float32)[:eng.dim] for x in vw], axis=0)
                mean = emb_to_blob(m / np.linalg.norm(m))
            con.execute("UPDATE students SET status=?, n_views=?, issues=?, mean_emb=?, updated_at=? WHERE id=?",
                        (status, len(vw), "; ".join(issues), mean, now_iso(), sid))
        audit("system", "reembed", f"{done} views -> {MODEL_PACK}, {len(failed)} failed", con)

    dups = flag_duplicates(s["duplicate_thresh"])
    log.info("Done: %d views re-embedded with %s, %d failed%s, %d look-alike pair(s) flagged.",
             done, MODEL_PACK, len(failed), f" ({', '.join(failed[:10])})" if failed else "", len(dups))


if __name__ == "__main__":
    main()
