/**
 * Whether a key pressed with focus on `target` is the canvas's: on the flow's canvas, or on the editor itself (the
 * builder, which takes focus when an empty part of the canvas is clicked). ⌘A and ⌘V did nothing after such a click:
 * the canvas's own element was not under the focus, the builder around it was.
 */
export function isCanvasTarget(target: Pick<Element, 'closest'> | null, builder: unknown): boolean {
  if (!target) return false;
  return target === builder || !!target.closest('.react-flow');
}

/** Whether `target` is where text is typed or selected: a right click there is for the browser's own Copy and Paste. */
export function isTextTarget(target: Pick<Element, 'closest'> | null): boolean {
  return !!target?.closest('input:not([type=checkbox], [type=radio], [type=range], [type=color], [type=button]), textarea, [contenteditable]:not([contenteditable=false]), .monaco-editor');
}

/**
 * Whether something dragged from the palette and let go at `point` lands on the canvas (`canvas`, its place on the
 * screen, of which the palette covers `coveredLeft` pixels where it lies over it). Let go anywhere else (back on the
 * palette, on the Properties, on the top bar) it is a drag thought better of: it added a step out of sight.
 */
export function dropsOnCanvas(point: { x: number; y: number }, canvas: { left: number; top: number; right: number; bottom: number }, coveredLeft = 0): boolean {
  return point.x >= canvas.left + coveredLeft && point.x < canvas.right && point.y >= canvas.top && point.y < canvas.bottom;
}
