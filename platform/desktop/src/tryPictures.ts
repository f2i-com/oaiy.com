/** The pictures a question or a change is tried with on the Orchestration page. */

/** What the desktop takes with one question: `decision.rs`, `MAX_IMAGES` and what they may be together. */
export const MAX_PICTURES = 8;
const MAX_BYTES = 11 * 1024 * 1024;
export const PICTURE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];

/** A file as a `data:` URL, or why it cannot be one of the pictures. */
export async function readPicture(file: File): Promise<string> {
  if (!PICTURE_TYPES.includes(file.type)) throw new Error(`“${file.name}” is not a PNG, JPEG or WebP picture.`);
  if (file.size > MAX_BYTES) throw new Error(`“${file.name}” is larger than 11 MB.`);
  return new Promise((done, lost) => {
    const reader = new FileReader();
    reader.onload = () => done(String(reader.result));
    reader.onerror = () => lost(new Error(`“${file.name}” could not be read.`));
    reader.readAsDataURL(file);
  });
}

/** Whether `urls` are few and small enough to be sent together. */
export const fitTogether = (urls: string[]) => urls.length <= MAX_PICTURES && urls.reduce((sum, url) => sum + url.length * 0.75, 0) <= MAX_BYTES;

/** A plain drawing to try with where no picture is at hand: a house by the sea, with things in it to be asked about. */
export function samplePicture(): string | null {
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [768, 768];
  let pen: CanvasRenderingContext2D | null = null;
  try {
    pen = canvas.getContext('2d');
  } catch {
    /* no canvas here */
  }
  if (!pen) return null;
  const fill = (color: string, draw: () => void) => {
    pen.fillStyle = color;
    pen.beginPath();
    draw();
    pen.fill();
  };
  const shape = (...points: [number, number][]) => points.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)));
  fill('#9fd3f0', () => pen.rect(0, 0, 768, 480));
  fill('#ffd84d', () => pen.arc(620, 130, 62, 0, Math.PI * 2));
  fill('#2f7fb8', () => pen.rect(0, 420, 768, 90));
  fill('#6bb35a', () => pen.rect(0, 500, 768, 268));
  fill('#f4ead7', () => pen.rect(180, 330, 260, 240));
  fill('#c0392b', () => shape([150, 340], [310, 210], [470, 340]));
  fill('#6b4226', () => pen.rect(280, 440, 70, 130));
  for (const x of [205, 375]) fill('#8fc7e8', () => pen.rect(x, 380, 44, 44));
  fill('#6b4226', () => pen.rect(588, 430, 28, 150));
  fill('#2e7d3a', () => pen.arc(602, 390, 84, 0, Math.PI * 2));
  fill('#ffffff', () => shape([60, 430], [130, 430], [118, 455], [72, 455]));
  fill('#e2574c', () => shape([95, 425], [95, 350], [135, 425]));
  return canvas.toDataURL('image/png');
}
