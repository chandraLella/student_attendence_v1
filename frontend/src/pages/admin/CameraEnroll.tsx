/* Guided camera enrollment: student details -> front / left 45 / right 45 captured with live
   pose guidance from the server (the same face model that enrolls them) -> review -> save.
   A view is captured automatically once the pose has been right for HOLD checks in a row. */
import { useCallback, useEffect, useRef, useState } from "react";
import { admin } from "../../api/endpoints";
import type { CameraEnrollResult, EnrollView, PoseCheck } from "../../api/types";
import { Modal } from "../../components/Modal";
import { SectionPicker } from "../../components/SectionPicker";
import { EnrollTag, Field, ProblemList } from "../../components/ui";
import { cameraErrorText, Facing, grabFrame, openCamera, stopCamera, takePhoto } from "../../lib/camera";
import { useSections } from "./useSections";

const STEPS: { view: EnrollView; title: string; hint: string }[] = [
  { view: "front", title: "Front", hint: "Look straight at the camera" },
  { view: "left45", title: "Left 45°", hint: "Turn your head to your right until your left cheek faces the camera" },
  { view: "right45", title: "Right 45°", hint: "Turn your head to your left until your right cheek faces the camera" },
];
const HOLD = 3;            // consecutive good checks before auto-capture (~1 s)
const CHECK_EVERY = 300;   // ms between pose checks
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

type Shot = { blob: Blob; url: string };
type Stage = "details" | "capture" | "review" | "saving" | "done";

export function CameraEnroll({ onClose }: { onClose: () => void }) {
  const { sections } = useSections();
  const [stage, setStage] = useState<Stage>("details");
  const [roll, setRoll] = useState(""); const [name, setName] = useState(""); const [secIds, setSecIds] = useState<number[]>([]);
  const [facing, setFacing] = useState<Facing>("user");
  const [step, setStep] = useState(0);
  const [shots, setShots] = useState<Partial<Record<EnrollView, Shot>>>({});
  const [check, setCheck] = useState<PoseCheck | null>(null);
  const [hold, setHold] = useState(0);
  const [ready, setReady] = useState(false);
  const [aspect, setAspect] = useState(4 / 3);
  const [err, setErr] = useState("");
  const [speak, setSpeak] = useState(false);
  const [result, setResult] = useState<CameraEnrollResult | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const view = STEPS[step].view;
  const shotsRef = useRef(shots);
  shotsRef.current = shots;

  // ---- camera on while capturing
  useEffect(() => {
    if (stage !== "capture") return;
    let live = true;
    setReady(false); setErr("");
    openCamera(facing, false).then((s) => {
      if (!live) return stopCamera(s);
      stream.current = s;
      if (video.current) { video.current.srcObject = s; video.current.play().catch(() => {}); }
    }).catch((e) => live && setErr(cameraErrorText(e)));
    return () => { live = false; stopCamera(stream.current); stream.current = null; };
  }, [stage, facing]);

  const nextMissing = (have: Partial<Record<EnrollView, Shot>>) => STEPS.findIndex((s) => !have[s.view]);

  const capture = useCallback(async () => {
    if (!stream.current || !video.current) return;
    const blob = await takePhoto(stream.current, video.current);
    const cur = shotsRef.current;
    const old = cur[view]; if (old) URL.revokeObjectURL(old.url);
    const next = { ...cur, [view]: { blob, url: URL.createObjectURL(blob) } };
    setShots(next);
    const i = nextMissing(next);
    if (i < 0) setStage("review"); else setStep(i);
    setHold(0); setCheck(null);
  }, [view]);

  // ---- live pose-check loop (one request in flight at a time)
  useEffect(() => {
    if (stage !== "capture" || !ready) return;
    let stop = false;
    const ac = new AbortController();
    (async () => {
      let run = 0;
      while (!stop) {
        const t0 = Date.now();
        try {
          const r = await admin.enrollCheck(await grabFrame(video.current!, 480, 0.8), view, ac.signal);
          if (stop) break;
          run = r.ok ? run + 1 : 0;
          setCheck(r); setHold(run);
          if (run >= HOLD) { await capture(); break; }
        } catch (e) {
          if (stop) break;
          setCheck({ ok: false, view, message: (e as Error).message || "Checking failed", box: null, yaw: null, pitch: null, roll: null, blur: null });
          run = 0;
        }
        await sleep(Math.max(0, CHECK_EVERY - (Date.now() - t0)));
      }
    })();
    return () => { stop = true; ac.abort(); };
  }, [stage, ready, view, capture]);

  // ---- optional spoken guidance (useful while the student's head is turned away from the screen)
  const lastSaid = useRef("");
  useEffect(() => {
    const m = check?.message;
    if (!speak || !m || m === lastSaid.current || !("speechSynthesis" in window)) return;
    lastSaid.current = m;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(m.replace(/ - /g, ". ")));
  }, [check?.message, speak]);

  useEffect(() => () => Object.values(shotsRef.current).forEach((s) => s && URL.revokeObjectURL(s.url)), []);

  const retake = (i: number) => { setStep(i); setHold(0); setCheck(null); setStage("capture"); };
  const reset = () => {
    Object.values(shots).forEach((s) => s && URL.revokeObjectURL(s.url));
    setShots({}); setStep(0); setRoll(""); setName(""); setResult(null); setStage("details");
  };
  const save = async () => {
    setStage("saving"); setErr("");
    try {
      const r = await admin.enrollCamera({ roll: roll.trim(), name: name.trim(), section_ids: secIds,
        shots: { front: shots.front!.blob, left45: shots.left45!.blob, right45: shots.right45!.blob } });
      setResult(r); setStage("done");
    } catch (e) { setErr((e as Error).message); setStage("review"); }
  };

  // face box from the server is in camera-frame fractions; the preview is mirrored for the front camera
  const box = check?.box && (facing === "user" ? [1 - check.box[2], check.box[1], 1 - check.box[0], check.box[3]] : check.box);
  const steps = <div className="steps">{STEPS.map((s, i) => <span key={s.view} className={`step ${shots[s.view] ? "done" : ""} ${stage === "capture" && i === step ? "on" : ""}`}>{i + 1}. {s.title}</span>)}</div>;

  return (
    <Modal wide title="Enroll with the camera" onClose={onClose}>
      {stage === "details" && <>
        <div className="form-grid">
          <Field label="Roll number"><input value={roll} autoFocus placeholder="e.g. 21CS001" onChange={(e) => setRoll(e.target.value)} /></Field>
          <Field label="Full name"><input value={name} placeholder="As it should appear on the sheet" onChange={(e) => setName(e.target.value)} /></Field>
        </div>
        <div className="field" style={{ marginTop: 12 }}>Sections (optional)<SectionPicker sections={sections} value={secIds} onChange={setSecIds} /></div>
        <p className="small muted" style={{ marginTop: 12 }}>Three photos are taken: front, then the head turned each way. Use even light on the face, no cap or mask; glasses are fine. If this roll number is already enrolled, their face photos are replaced and their sections are kept.</p>
        <div className="modal-foot"><button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={!roll.trim() || !name.trim()} onClick={() => setStage("capture")}>Start camera</button></div>
      </>}

      {stage === "capture" && <>
        {steps}
        <p className="cam-hint"><b>{STEPS[step].title}:</b> {STEPS[step].hint}</p>
        {err ? <div className="notice" style={{ color: "var(--absent)" }}>{err}</div> : (
          <div className={`cam ${facing === "user" ? "mirror" : ""}`} style={{ aspectRatio: String(aspect), width: `min(100%, calc(62vh * ${aspect}))` }}>
            <video ref={video} playsInline muted onLoadedMetadata={(e) => { const v = e.currentTarget; setAspect(v.videoWidth / v.videoHeight || 4 / 3); setReady(true); }} />
            <div className="cam-oval" />
            {box && <div className={`cam-box ${check?.ok ? "ok" : ""}`} style={{ left: `${box[0] * 100}%`, top: `${box[1] * 100}%`, width: `${(box[2] - box[0]) * 100}%`, height: `${(box[3] - box[1]) * 100}%` }} />}
            <div className={`cam-msg ${check?.ok ? "ok" : ""}`} aria-live="polite">
              {!ready ? "Starting camera" : check?.message ?? "Looking for a face"}
              {check?.ok && <span className="hold">{Array.from({ length: HOLD }, (_, i) => <i key={i} className={i < hold ? "on" : ""} />)}</span>}
            </div>
          </div>
        )}
        <div className="row" style={{ marginTop: 12 }}>
          <button className="btn" onClick={() => setFacing((f) => (f === "user" ? "environment" : "user"))}>Switch camera</button>
          <button className="btn ghost" disabled={!ready || !check?.box} onClick={capture} title="Capture without waiting for the pose check">Capture now</button>
          <label className="check"><input type="checkbox" checked={speak} onChange={(e) => setSpeak(e.target.checked)} />Read instructions aloud</label>
          <span className="spacer" />
          {Object.keys(shots).length > 0 && <button className="btn" onClick={() => setStage("review")}>Review photos</button>}
          <button className="btn ghost" onClick={onClose}>Cancel</button>
        </div>
      </>}

      {(stage === "review" || stage === "saving") && <>
        {steps}
        <div className="faces" style={{ margin: "12px 0" }}>
          {STEPS.map((s, i) => <div className="facecard shotcard" key={s.view}>
            {shots[s.view] ? <img src={shots[s.view]!.url} alt={s.title} /> : <div className="shot-empty">Not taken</div>}
            <div className="cap"><b>{s.title}</b><br /><button className="btn sm" disabled={stage === "saving"} onClick={() => retake(i)}>{shots[s.view] ? "Retake" : "Take"}</button></div>
          </div>)}
        </div>
        {err && <div className="notice" style={{ color: "var(--absent)" }}>{err}</div>}
        <div className="modal-foot"><button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={stage === "saving" || nextMissing(shots) >= 0} onClick={save}>{stage === "saving" ? "Saving" : `Enroll ${name || roll}`}</button></div>
      </>}

      {stage === "done" && result && <>
        <div className="notice">
          <b>{result.name}</b> ({result.roll}) {result.created ? "enrolled" : "re-enrolled"}: <EnrollTag s={result.status} />
          {!!result.issues.length && <><br /><span style={{ color: "var(--review)" }}>Check these photos:</span><ProblemList items={result.issues} /></>}
          {!!result.duplicates.length && <><br /><span style={{ color: "var(--review)" }}>This face looks like another enrolled student. Make sure it isn't the same person under two roll numbers:</span>
            <ProblemList items={result.duplicates.map((d) => `${d.a} and ${d.b} (${d.similarity})`)} /></>}
        </div>
        <div className="modal-foot"><button className="btn" onClick={onClose}>Close</button><button className="btn primary" onClick={reset}>Enroll next student</button></div>
      </>}
    </Modal>
  );
}
