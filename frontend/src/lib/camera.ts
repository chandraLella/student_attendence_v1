/* Camera helpers shared by class-photo capture and camera enrollment.
   Browsers only expose the camera on a secure origin: https://... or http://localhost.
   Inside a Capacitor / Cordova mobile wrapper the same getUserMedia calls work once the
   app declares camera permission (AndroidManifest CAMERA, iOS NSCameraUsageDescription). */

export type Facing = "user" | "environment";

/** Why the in-app camera can't be used here, or null if it can. */
export function cameraUnavailableReason(): string | null {
  if (!window.isSecureContext) return "The camera only works over HTTPS (or on localhost). Open the app with https:// to use it.";
  if (!navigator.mediaDevices?.getUserMedia) return "This browser can't open the camera.";
  return null;
}

/** True on phones/tablets, where <input capture> opens the native camera app. */
export const isTouchDevice = () => window.matchMedia?.("(pointer: coarse)").matches ?? false;

export async function openCamera(facing: Facing, highRes: boolean): Promise<MediaStream> {
  const size = highRes ? { width: { ideal: 3840 }, height: { ideal: 2160 } } : { width: { ideal: 1280 }, height: { ideal: 720 } };
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: facing }, ...size } });
  } catch (e) {
    if ((e as DOMException).name === "OverconstrainedError") {      // old devices reject big sizes
      return navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: facing } } });
    }
    throw e;
  }
}

export const stopCamera = (s: MediaStream | null) => s?.getTracks().forEach((t) => t.stop());

export function cameraErrorText(e: unknown): string {
  const n = (e as DOMException)?.name;
  if (n === "NotAllowedError" || n === "SecurityError") return "Camera permission was denied. Allow camera access for this site in the browser settings, then try again.";
  if (n === "NotFoundError" || n === "OverconstrainedError") return "No camera was found on this device.";
  if (n === "NotReadableError") return "The camera is being used by another app. Close it and try again.";
  return (e as Error)?.message || "Could not open the camera.";
}

/** Current video frame as JPEG. maxSide downsizes (used for the small live pose checks). */
export function grabFrame(video: HTMLVideoElement, maxSide?: number, quality = 0.92): Promise<Blob> {
  const w = video.videoWidth, h = video.videoHeight;
  const s = maxSide ? Math.min(1, maxSide / Math.max(w, h)) : 1;
  const c = document.createElement("canvas");
  c.width = Math.round(w * s); c.height = Math.round(h * s);
  c.getContext("2d")!.drawImage(video, 0, 0, c.width, c.height);
  return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error("Capture failed"))), "image/jpeg", quality));
}

/** Best-quality still: ImageCapture.takePhoto (full sensor resolution, Chrome/Android),
    falling back to the largest video frame. The image is never mirrored. */
export async function takePhoto(stream: MediaStream, video: HTMLVideoElement): Promise<Blob> {
  const track = stream.getVideoTracks()[0];
  const IC = (window as unknown as { ImageCapture?: new (t: MediaStreamTrack) => { takePhoto(): Promise<Blob> } }).ImageCapture;
  if (IC && track) {
    try { return await new IC(track).takePhoto(); } catch { /* fall back to a video frame */ }
  }
  return grabFrame(video);
}

export const blobToFile = (b: Blob, name: string) => new File([b], name, { type: b.type || "image/jpeg", lastModified: Date.now() });
