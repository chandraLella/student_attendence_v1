import { useEffect, useMemo, useRef, useState } from "react";
import { pollJob } from "../../api/client";
import { classes } from "../../api/endpoints";
import type { RecognizeResult } from "../../api/types";
import { CameraCapture } from "../../components/CameraCapture";
import { useToast } from "../../components/Toast";
import { cameraUnavailableReason, isTouchDevice } from "../../lib/camera";
import { Dropzone, ProgressBar } from "../../components/ui";

const isImage = (f: File) => /image|heic|heif/i.test(f.type) || /\.(heic|heif)$/i.test(f.name);

export function PhotoUploader({ tid, section, maxPhotos = 10, onDone }: { tid: number; section: string; maxPhotos?: number; onDone: () => void }) {
  const { toast, fail } = useToast();
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [msg, setMsg] = useState("");
  const [camOpen, setCamOpen] = useState(false);
  const nativeCam = useRef<HTMLInputElement>(null);
  const camBlocked = cameraUnavailableReason();
  /** Adds to the current selection (camera shots + picked files can be mixed). */
  const addFiles = (fs: File[]) => {
    const imgs = fs.filter(isImage);
    const all = [...files, ...imgs];
    if (all.length > maxPhotos) toast(`Only the first ${maxPhotos} photos were kept`);
    setFiles(all.slice(0, maxPhotos));
  };
  const previews = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files]);
  useEffect(() => () => previews.forEach(URL.revokeObjectURL), [previews]);

  const run = async () => {
    setBusy(true); setProgress(0); setMsg("Uploading");
    try {
      const { job_id } = await classes.uploadPhotos(tid, files, (p) => setProgress(p * 0.3));
      const r = await pollJob<RecognizeResult>(job_id, (j) => { setMsg(j.message); if (j.total) setProgress(0.3 + (0.7 * j.progress) / j.total); });
      toast(r.newly_present ? `${r.newly_present} student${r.newly_present > 1 ? "s" : ""} marked present from ${r.faces} faces` : `No new students found in ${r.faces} faces`, "ok");
      setFiles([]); onDone();
    } catch (e) { fail(e); } finally { setBusy(false); setMsg(""); }
  };

  return (
    <section className="panel">
      <div className="panel-head"><div><h2>Mark from class photos</h2>
        <p className="muted small">Take 3 to 6 photos from different corners. Only students of {section} are matched. Uploading again only adds students who were missed; it never removes anyone or changes your edits.</p></div></div>
      <Dropzone accept="image/*,.heic,.heif" multiple disabled={busy} title="Drop class photos here or click to choose" hint={`JPG, PNG or HEIC. Up to ${maxPhotos} photos per round.`}
        onFiles={addFiles} />
      <div className="row" style={{ marginTop: 10 }}>
        <button className="btn" disabled={busy || !!camBlocked || files.length >= maxPhotos} title={camBlocked ?? ""} onClick={() => setCamOpen(true)}>Take photos with camera</button>
        {isTouchDevice() && <>
          {/* phones: the native camera app gives full-resolution, HDR stills */}
          <button className="btn ghost" disabled={busy} onClick={() => nativeCam.current?.click()}>Use phone camera app</button>
          <input ref={nativeCam} type="file" accept="image/*" capture="environment" hidden
            onChange={(e) => { const f = e.target.files; if (f?.length) addFiles([...f]); e.target.value = ""; }} />
        </>}
        {camBlocked && <span className="small faint">{camBlocked}</span>}
      </div>
      {!!files.length && <div className="files">{previews.map((u, i) => (
        <span className="shot" key={u}><img src={u} alt={files[i].name} title={files[i].name} />
          {!busy && <button className="btn sm ghost" aria-label={`Remove ${files[i].name}`} onClick={() => setFiles((cur) => cur.filter((_, j) => j !== i))}>×</button>}</span>))}
      </div>}
      {camOpen && <CameraCapture max={maxPhotos - files.length} onClose={() => setCamOpen(false)} onDone={(fs) => { addFiles(fs); setCamOpen(false); }} />}
      <div className="row" style={{ marginTop: 12 }}>
        <button className="btn primary" disabled={!files.length || busy} onClick={run}>Mark attendance from photos</button>
        <span className="muted small">{busy ? msg : files.length ? `${files.length} photo${files.length > 1 ? "s" : ""} ready` : ""}</span>
      </div>
      {busy && <ProgressBar value={progress} />}
    </section>
  );
}
