/* In-app camera for class photos: live preview, shutter, switch camera, then hand the
   shots back as Files so they go through the same upload path as picked files. */
import { useEffect, useMemo, useRef, useState } from "react";
import { blobToFile, cameraErrorText, Facing, openCamera, stopCamera, takePhoto } from "../lib/camera";
import { Modal } from "./Modal";

export function CameraCapture({ max, onDone, onClose }: { max: number; onDone: (files: File[]) => void; onClose: () => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const [facing, setFacing] = useState<Facing>("environment");     // rear camera: pointing at the class
  const [err, setErr] = useState("");
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [flash, setFlash] = useState(false);
  const [shots, setShots] = useState<File[]>([]);
  const urls = useMemo(() => shots.map((f) => URL.createObjectURL(f)), [shots]);
  useEffect(() => () => urls.forEach(URL.revokeObjectURL), [urls]);

  useEffect(() => {
    let live = true;
    setReady(false); setErr("");
    openCamera(facing, true).then((s) => {
      if (!live) return stopCamera(s);
      stream.current = s;
      if (video.current) { video.current.srcObject = s; video.current.play().catch(() => {}); }
    }).catch((e) => live && setErr(cameraErrorText(e)));
    return () => { live = false; stopCamera(stream.current); stream.current = null; };
  }, [facing]);

  const shoot = async () => {
    if (!stream.current || !video.current || shots.length >= max) return;
    setBusy(true); setFlash(true); setTimeout(() => setFlash(false), 150);
    try {
      const b = await takePhoto(stream.current, video.current);
      setShots((s) => [...s, blobToFile(b, `camera_${s.length + 1}.jpg`)]);
    } catch (e) { setErr(cameraErrorText(e)); } finally { setBusy(false); }
  };

  return (
    <Modal wide title="Take class photos" onClose={onClose} footer={<>
      <span className="small muted" style={{ marginRight: "auto" }}>{shots.length} of {max} photos</span>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={!shots.length} onClick={() => onDone(shots)}>Use {shots.length || ""} photo{shots.length === 1 ? "" : "s"}</button></>}>
      {err ? <div className="notice" style={{ color: "var(--absent)" }}>{err}</div> : (
        <div className={`cam ${facing === "user" ? "mirror" : ""} ${flash ? "flash" : ""}`}>
          <video ref={video} playsInline muted onLoadedMetadata={() => setReady(true)} />
          {!ready && <div className="cam-msg">Starting camera</div>}
        </div>
      )}
      <p className="small muted" style={{ margin: "10px 0" }}>Stand at a corner, fit as many rows as you can, and keep faces sharp. Take 3 to 6 photos from different corners.</p>
      <div className="row">
        <button className="btn primary" disabled={!ready || busy || shots.length >= max} onClick={shoot}>Take photo</button>
        <button className="btn" onClick={() => setFacing((f) => (f === "user" ? "environment" : "user"))}>Switch camera</button>
      </div>
      {!!shots.length && <div className="files">{urls.map((u, i) => (
        <span className="shot" key={u}><img src={u} alt={`Photo ${i + 1}`} />
          <button className="btn sm ghost" aria-label={`Remove photo ${i + 1}`} onClick={() => setShots((s) => s.filter((_, j) => j !== i))}>×</button></span>))}
      </div>}
    </Modal>
  );
}
