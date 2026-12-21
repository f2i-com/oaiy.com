/**
 * The three inputs and the spark in OAIY's mark, drawn as bundles of curves.
 * Keep the artwork in the page palette, including on a light background.
 */
const strands = Array.from({ length: 54 }, (_, i) => {
  const t = i / 53;
  const twist = Math.sin(t * Math.PI * 2);
  const fan = Math.sin(t * Math.PI);
  return [
    `M120 98 C${290 + twist * 70} ${98 - fan * 205} ${254 + t * 100} ${268 + fan * 150} 512 260`,
    `M47 260 C206 ${200 + 172 * t} ${342 + 65 * twist} ${65 + t * 279} 512 260`,
    `M130 422 C${278 + twist * 90} ${450 + fan * 140} ${323 + t * 64} ${111 - fan * 16} 512 260`,
  ];
});

export default function Signal() {
  return (
    <svg className="hero-signal" viewBox="0 0 650 520" fill="none" aria-hidden="true">
      <defs>
        <radialGradient id="signal-halo" color="#7258ff">
          <stop stopColor="currentColor" stopOpacity=".68" />
          <stop offset=".28" stopColor="currentColor" stopOpacity=".22" />
          <stop offset="1" stopColor="currentColor" stopOpacity="0" />
        </radialGradient>
        {['#9f82ff', '#72b8ff', '#7964ff'].map((color, i) => (
          <linearGradient key={color} id={`signal-${i}`}>
            <stop stopColor={color} />
            <stop offset=".42" stopColor={['#7963ff', '#59a7ff', '#ac7dff'][i]} />
            <stop offset=".87" stopColor={['#cda2ff', '#668bff', '#7d7cff'][i]} />
            <stop offset="1" stopColor="currentColor" />
          </linearGradient>
        ))}
        <path id="signal-star" d="M0 -68C8 -16 16 -8 68 0C16 8 8 16 0 68C-8 16 -16 8 -68 0C-16 -8 -8 -16 0 -68Z" />
      </defs>
      <g>
        <ellipse cx="345" cy="267" rx="345" ry="232" fill="url(#signal-halo)" opacity=".57" />
        <circle cx="512" cy="260" r="171" fill="url(#signal-halo)" />
      </g>
      {strands.map((lines, i) => lines.map((line, j) => (
        <path key={i * 3 + j} d={line} stroke={`url(#signal-${j})`}
          strokeWidth={i % 17 ? .8 : 1.35} opacity={i % 17 ? .52 : .98} />
      )))}
      {[[120, 98], [47, 260], [130, 422]].map(([x, y], i) => (
        <g key={x} transform={`translate(${x} ${y})`} color={i === 1 ? '#68baff' : '#af8aff'}>
          <circle r="52" fill="url(#signal-halo)" />
          <circle r="15" stroke="currentColor" strokeOpacity=".55" />
          <circle r="8" fill="currentColor" />
          <circle r="5.5" fill="white" />
        </g>
      ))}
      <g transform="translate(512 260)">
        <circle r="101" fill="url(#signal-halo)" />
        <circle r="79" stroke="currentColor" strokeOpacity=".18" />
        <circle r="112" stroke="currentColor" strokeOpacity=".13" strokeDasharray="2 7" />
        <use href="#signal-star" fill="currentColor" />
      </g>
      {[[357, 86, .18], [592, 137, .12], [321, 406, .15], [54, 368, .08], [450, 130, .08], [556, 396, .2]].map(([x, y, s]) => (
        <use key={x} href="#signal-star" transform={`translate(${x} ${y}) scale(${s})`} fill="currentColor" opacity=".85" />
      ))}
    </svg>
  );
}
