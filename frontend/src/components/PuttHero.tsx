import { ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

/*
 * A full-screen putting green that plays a putt as the page scrolls:
 * the line is read, the pin is pulled, the ball rolls a breaking putt, hangs
 * on the lip, drops, and then the cup opens up to swallow the screen and
 * reveal the next section. Everything is driven by how far the visitor has
 * scrolled through the hero; frames are written straight to the DOM so React
 * never re-renders while scrolling.
 */

interface Props {
  /** Copy shown over the green before the putt (fades out as it rolls). */
  children?: ReactNode
  /** Shown inside the cup once it has opened: the top of the next screen. */
  reveal?: ReactNode
}

const NAV_H = 64 // px, height of the sticky navbar above the hero
const PUTT_FEET = 34

const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v))
const lerp = (a: number, b: number, t: number) => a + (b - a) * t
/** Progress (0..1) through the phase that runs from a to b. */
const seg = (p: number, [a, b]: readonly [number, number]) => clamp((p - a) / (b - a))
const easeOut = (t: number) => 1 - (1 - t) ** 3
const easeIn = (t: number) => t ** 3
const easeInOut = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2)

// Phases, as fractions of the scroll through the hero.
const PHASE = {
  cue: [0, 0.05],
  copy: [0.02, 0.22],
  line: [0.02, 0.24],
  flag: [0.12, 0.3],
  roll: [0.06, 0.56],
  hang: [0.56, 0.63],
  drop: [0.63, 0.69],
  ripple: [0.68, 0.8],
  reveal: [0.7, 0.93],
  title: [0.87, 0.99],
} as const

export function usePrefersReducedMotion() {
  const query = '(prefers-reduced-motion: reduce)'
  const [reduced, setReduced] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const mq = window.matchMedia(query)
    const onChange = () => setReduced(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  return reduced
}

type Pt = { x: number; y: number }

function layout(W: number, H: number) {
  const portrait = W < H * 0.9
  const k = clamp(Math.sqrt(W * H) / 1150, 0.62, 1.15)
  const hole = { rx: 40 * k, ry: 15 * k }
  const ballR = 15 * k
  const cup: Pt = portrait ? { x: W * 0.7, y: H * 0.77 } : { x: W * 0.74, y: H * 0.57 }
  const start: Pt = portrait ? { x: W * 0.16, y: H * 0.93 } : { x: W * 0.14, y: H * 0.88 }
  // The ball dies into the cup over its upper-left edge, after breaking right.
  const a = (200 / 180) * Math.PI
  const lip: Pt = { x: cup.x + hole.rx * Math.cos(a), y: cup.y + hole.ry * Math.sin(a) }
  const run = cup.x - start.x
  const c1: Pt = { x: start.x + run * 0.38, y: start.y - (start.y - cup.y) * 1.05 }
  const c2: Pt = { x: lip.x - run * 0.16, y: lip.y - H * 0.14 }
  const path = `M ${start.x} ${start.y} C ${c1.x} ${c1.y}, ${c2.x} ${c2.y}, ${lip.x} ${lip.y}`
  const flagH = portrait ? clamp(H * 0.17, 100, 200) : clamp(H * 0.3, 150, 280)
  return { W, H, k, hole, ballR, cup, start, lip, path, flagH, portrait }
}

type Layout = ReturnType<typeof layout>

export default function PuttHero({ children, reveal }: Props) {
  const reduced = usePrefersReducedMotion()
  const trackRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState(() => ({
    W: window.innerWidth,
    H: Math.max(480, window.innerHeight - NAV_H),
  }))
  const g = useMemo(() => layout(size.W, size.H), [size.W, size.H])

  const r = {
    scene: useRef<HTMLDivElement>(null),
    copy: useRef<HTMLDivElement>(null),
    cue: useRef<HTMLDivElement>(null),
    hud: useRef<HTMLDivElement>(null),
    hudValue: useRef<HTMLSpanElement>(null),
    path: useRef<SVGPathElement>(null),
    lineMask: useRef<SVGPathElement>(null),
    line: useRef<SVGPathElement>(null),
    trail: useRef<SVGPathElement>(null),
    flag: useRef<SVGGElement>(null),
    flagShadow: useRef<SVGGElement>(null),
    ballWrap: useRef<SVGGElement>(null),
    ball: useRef<SVGGElement>(null),
    ballShadow: useRef<SVGEllipseElement>(null),
    ballDark: useRef<SVGCircleElement>(null),
    dimples: useRef<SVGPatternElement>(null),
    ripple: useRef<SVGEllipseElement>(null),
    reveal: useRef<HTMLDivElement>(null),
    ring: useRef<HTMLDivElement>(null),
    title: useRef<HTMLDivElement>(null),
  }
  const lenRef = useRef(0)
  const progressRef = useRef(0)

  // Track the stage size.
  useLayoutEffect(() => {
    const el = stageRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize((s) => (s.W === width && s.H === height ? s : { W: width, H: height }))
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Draw one frame for scroll progress p (0..1).
  const render = (p: number) => {
    const path = r.path.current
    const len = lenRef.current
    if (!path || !len) return
    const set = (el: HTMLElement | SVGElement | null, style: Partial<CSSStyleDeclaration>) =>
      el && Object.assign(el.style, style)

    // Copy and scroll cue fade away as the putt starts.
    const tCopy = seg(p, PHASE.copy)
    set(r.copy.current, {
      opacity: String(1 - tCopy),
      transform: `translateY(${-56 * easeIn(tCopy)}px)`,
      visibility: tCopy >= 1 ? 'hidden' : 'visible',
    })
    set(r.cue.current, { opacity: String(1 - seg(p, PHASE.cue)) })

    // Read the line: a dotted aim line draws out toward the hole.
    const tLine = easeInOut(seg(p, PHASE.line))
    r.lineMask.current?.setAttribute('stroke-dasharray', `${len * tLine} ${len + 1}`)
    set(r.line.current, { opacity: String(0.6 * (1 - seg(p, [0.5, 0.66]))) })

    // Pull the pin.
    const tFlag = easeInOut(seg(p, PHASE.flag))
    r.flag.current?.setAttribute('transform', `translate(0 ${-g.flagH * 0.45 * tFlag})`)
    set(r.flag.current, { opacity: String(1 - tFlag) })
    set(r.flagShadow.current, { opacity: String(1 - clamp(tFlag * 1.6)) })

    // Roll: fast off the putter face, dying at the hole like a real putt.
    const tRoll = seg(p, PHASE.roll)
    const dist = len * (1 - (1 - tRoll) ** 2.2)
    const pt = path.getPointAtLength(dist)
    const behind = path.getPointAtLength(Math.max(0, dist - 2))
    const heading = Math.atan2(pt.y - behind.y, pt.x - behind.x || 1)
    let x = pt.x
    let y = pt.y

    // Hang on the lip for a beat...
    const tHang = seg(p, PHASE.hang)
    if (tHang > 0) {
      const creep = 0.12 * easeOut(tHang) + Math.sin(tHang * Math.PI * 3) * 0.035 * (1 - tHang)
      x += (g.cup.x - g.lip.x) * creep
      y += (g.cup.y - g.lip.y) * creep
    }

    // ...then drop.
    const tDrop = seg(p, PHASE.drop)
    const sink = easeIn(tDrop)
    if (tDrop > 0) {
      const glide = easeOut(tDrop)
      x = lerp(x, g.cup.x - g.hole.rx * 0.1, glide)
      y = lerp(y, g.cup.y, glide) + sink * g.ballR * 2.6
    }

    const depth = clamp((g.start.y - Math.min(y, g.cup.y)) / (g.start.y - g.cup.y))
    const s = lerp(1.15, 0.92, depth) * (1 - 0.15 * sink)
    r.ball.current?.setAttribute('transform', `translate(${x} ${y}) scale(${s})`)
    r.ballDark.current?.setAttribute('opacity', String(sink * 0.85))
    r.ballShadow.current?.setAttribute('opacity', String(1 - clamp(tDrop * 2.5)))
    const wrap = r.ballWrap.current
    if (wrap) {
      if (tDrop > 0) wrap.setAttribute('clip-path', 'url(#putt-cup-clip)')
      else wrap.removeAttribute('clip-path')
      wrap.style.visibility = tDrop >= 1 ? 'hidden' : 'visible'
    }
    // Dimples slide across the ball in the direction of travel, so it reads as rolling.
    const roll = (dist / s) * 0.55
    r.dimples.current?.setAttribute(
      'patternTransform',
      `translate(${Math.cos(heading) * roll} ${Math.sin(heading) * roll})`,
    )

    // The ball leaves a darker line through the dew.
    r.trail.current?.setAttribute('stroke-dasharray', `${dist} ${len + 1}`)
    set(r.trail.current, { opacity: String(1 - seg(p, [0.7, 0.85])) })

    // Distance readout.
    const hud = r.hudValue.current
    if (hud) {
      const feet = PUTT_FEET * (1 - dist / len)
      const text =
        tDrop > 0.4 ? 'Holed' : tHang > 0 ? 'On the lip' : `${feet < 1 ? feet.toFixed(1) : Math.round(feet)} ft`
      if (hud.textContent !== text) hud.textContent = text
    }
    set(r.hud.current, { opacity: String(1 - seg(p, [0.72, 0.8])) })

    // A ring of relief ripples out of the cup.
    const tRip = seg(p, PHASE.ripple)
    const rip = r.ripple.current
    if (rip) {
      rip.setAttribute('transform', `translate(${g.cup.x} ${g.cup.y}) scale(${1 + 1.8 * easeOut(tRip)})`)
      rip.setAttribute('opacity', tRip > 0 && tRip < 1 ? String(0.7 * (1 - tRip)) : '0')
    }

    // Fall into the cup: the green zooms toward the hole while the hole opens
    // up (and rounds out of perspective) until it fills the screen.
    const tRev = seg(p, PHASE.reveal)
    const pan = easeInOut(tRev)
    const cx = lerp(g.cup.x, g.W / 2, pan)
    const cy = lerp(g.cup.y, g.H / 2, pan)
    // Zoom in, but never less than it takes for the panned green to still fill the stage.
    const zoom = Math.max(
      1 + 2.2 * easeIn(tRev),
      cx / g.cup.x,
      (g.W - cx) / (g.W - g.cup.x),
      cy / g.cup.y,
      (g.H - cy) / (g.H - g.cup.y),
    )
    set(r.scene.current, {
      transform: `translate(${cx - g.cup.x}px, ${cy - g.cup.y}px) scale(${zoom})`,
    })
    const rev = r.reveal.current
    const ring = r.ring.current
    if (rev && ring) {
      if (tRev <= 0) {
        rev.style.visibility = 'hidden'
        ring.style.visibility = 'hidden'
      } else {
        const cover = Math.hypot(Math.max(cx, g.W - cx), Math.max(cy, g.H - cy)) * 1.04
        const holeRx = g.hole.rx * zoom
        const rx = lerp(holeRx, cover, easeIn(tRev))
        const ry = rx * lerp(g.hole.ry / g.hole.rx, 1, easeInOut(tRev))
        rev.style.visibility = 'visible'
        rev.style.clipPath = `ellipse(${rx}px ${ry}px at ${cx}px ${cy}px)`
        ring.style.visibility = 'visible'
        Object.assign(ring.style, {
          left: `${cx - rx}px`,
          top: `${cy - ry}px`,
          width: `${rx * 2}px`,
          height: `${ry * 2}px`,
          borderWidth: `${lerp(2, 5, tRev)}px`,
          opacity: String(0.55 * (1 - seg(tRev, [0.2, 0.7]))),
        })
      }
    }

    const tTitle = easeOut(seg(p, PHASE.title))
    set(r.title.current, {
      opacity: String(tTitle),
      transform: `translateY(${28 * (1 - tTitle)}px)`,
    })
  }

  // Keep the latest render (it closes over the layout) for the scroll loop.
  const renderRef = useRef(render)
  renderRef.current = render

  // New layout: measure the putt and redraw the current frame.
  useLayoutEffect(() => {
    lenRef.current = r.path.current?.getTotalLength() ?? 0
    renderRef.current(reduced ? 0 : progressRef.current)
  }, [g, reduced])

  // Scroll loop: ease the drawn progress toward the scroll position, so the
  // ball moves with a little weight instead of snapping to the wheel.
  useEffect(() => {
    if (reduced) return
    let raf = 0
    let target = 0

    const measure = () => {
      const el = trackRef.current
      if (!el) return 0
      const rect = el.getBoundingClientRect()
      const travel = rect.height - (window.innerHeight - NAV_H)
      return clamp((NAV_H - rect.top) / Math.max(1, travel))
    }
    const tick = () => {
      const cur = progressRef.current
      const next = Math.abs(target - cur) < 0.0005 ? target : lerp(cur, target, 0.12)
      progressRef.current = next
      renderRef.current(next)
      raf = next === target ? 0 : requestAnimationFrame(tick)
    }
    const onScroll = () => {
      target = measure()
      if (!raf) raf = requestAnimationFrame(tick)
    }

    // Start where the page already is (e.g. after a reload mid-scroll).
    target = measure()
    progressRef.current = target
    renderRef.current(target)
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll)
    return () => {
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
      cancelAnimationFrame(raf)
    }
  }, [reduced])

  const { W, H, k, hole, ballR, cup, flagH } = g
  const flagW = 74 * k
  const flagHt = 46 * k

  return (
    <div
      ref={trackRef}
      className="relative"
      // The extra height is the scroll distance the putt plays over.
      style={{ height: reduced ? `calc(100vh - ${NAV_H}px)` : `calc(100vh - ${NAV_H}px + 210vh)` }}
    >
      <div
        ref={stageRef}
        className="sticky overflow-hidden bg-pine"
        style={{ top: NAV_H, height: `calc(100vh - ${NAV_H}px)`, minHeight: 480 }}
      >
        {/* The green */}
        <div
          ref={r.scene}
          className="absolute inset-0 will-change-transform"
          style={{ transformOrigin: `${cup.x}px ${cup.y}px` }}
        >
          <GreenBackdrop g={g} />

          <svg className="absolute inset-0" width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden>
            <defs>
              <radialGradient id="putt-ball-shade" cx="36%" cy="30%" r="78%">
                <stop offset="0" stopColor="#fff" stopOpacity="0.95" />
                <stop offset="0.45" stopColor="#fff" stopOpacity="0" />
                <stop offset="1" stopColor="#4d5b52" stopOpacity="0.6" />
              </radialGradient>
              <pattern
                id="putt-dimples"
                ref={r.dimples}
                width={ballR * 0.42}
                height={ballR * 0.42}
                patternUnits="userSpaceOnUse"
              >
                <circle cx={ballR * 0.1} cy={ballR * 0.1} r={ballR * 0.085} fill="#1c2a22" opacity="0.16" />
                <circle cx={ballR * 0.31} cy={ballR * 0.31} r={ballR * 0.085} fill="#1c2a22" opacity="0.16" />
              </pattern>
              <radialGradient id="putt-hole-depth" cx="50%" cy="35%" r="70%">
                <stop offset="0" stopColor="#0a2219" />
                <stop offset="1" stopColor="#020a06" />
              </radialGradient>
              <linearGradient id="putt-liner" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="#f4f1e6" />
                <stop offset="1" stopColor="#9fa79f" />
              </linearGradient>
              <clipPath id="putt-hole-clip">
                <ellipse cx={cup.x} cy={cup.y} rx={hole.rx} ry={hole.ry} />
              </clipPath>
              {/* While the ball drops it is visible above the cup and inside the opening. */}
              <clipPath id="putt-cup-clip">
                <rect x="0" y="0" width={W} height={cup.y - hole.ry * 0.2} />
                <ellipse cx={cup.x} cy={cup.y} rx={hole.rx * 0.97} ry={hole.ry * 0.97} />
              </clipPath>
              <mask id="putt-line-mask" maskUnits="userSpaceOnUse">
                <path
                  ref={r.lineMask}
                  d={g.path}
                  fill="none"
                  stroke="#fff"
                  strokeWidth={20}
                  strokeDasharray="0 100000"
                />
              </mask>
              <filter id="putt-soft" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation={2.2 * k} />
              </filter>
            </defs>

            {/* Putt geometry (measured, never drawn) */}
            <path ref={r.path} d={g.path} fill="none" stroke="none" />

            {/* Line through the dew */}
            <path
              ref={r.trail}
              d={g.path}
              fill="none"
              stroke="#0b2a1a"
              strokeOpacity="0.2"
              strokeWidth={ballR * 1.1}
              strokeLinecap="round"
              strokeDasharray="0 100000"
            />

            {/* Aim line */}
            <path
              ref={r.line}
              d={g.path}
              fill="none"
              stroke="#f6f1e3"
              strokeWidth={2.2 * k}
              strokeLinecap="round"
              strokeDasharray={`0.1 ${11 * k}`}
              mask="url(#putt-line-mask)"
            />

            {/* Cup */}
            <ellipse cx={cup.x} cy={cup.y + 1.5 * k} rx={hole.rx + 5 * k} ry={hole.ry + 2.5 * k} fill="#173f27" opacity="0.55" />
            <ellipse cx={cup.x} cy={cup.y} rx={hole.rx} ry={hole.ry} fill="url(#putt-liner)" />
            <ellipse
              cx={cup.x}
              cy={cup.y + hole.ry * 0.42}
              rx={hole.rx * 1.02}
              ry={hole.ry * 1.05}
              fill="url(#putt-hole-depth)"
              clipPath="url(#putt-hole-clip)"
            />
            <path
              d={`M ${cup.x - hole.rx} ${cup.y} A ${hole.rx} ${hole.ry} 0 0 0 ${cup.x + hole.rx} ${cup.y}`}
              fill="none"
              stroke="#cfe8c4"
              strokeOpacity="0.35"
              strokeWidth={1.4 * k}
            />
            <ellipse
              ref={r.ripple}
              cx="0"
              cy="0"
              rx={hole.rx}
              ry={hole.ry}
              fill="none"
              stroke="#f6f1e3"
              strokeWidth={1.5 * k}
              opacity="0"
              vectorEffect="non-scaling-stroke"
            />

            {/* Pin and its shadow */}
            <g ref={r.flagShadow} filter="url(#putt-soft)" opacity="1">
              <line
                x1={cup.x}
                y1={cup.y}
                x2={cup.x + flagH * 0.62}
                y2={cup.y + flagH * 0.16}
                stroke="#04160c"
                strokeOpacity="0.28"
                strokeWidth={3 * k}
              />
              <path
                d={`M ${cup.x + flagH * 0.62} ${cup.y + flagH * 0.16}
                    l ${flagW * 0.85} ${flagW * 0.32}
                    l ${-flagHt * 0.62} ${-flagHt * 0.16}
                    l ${-flagW * 0.85} ${-flagW * 0.32} z`}
                fill="#04160c"
                fillOpacity="0.2"
              />
            </g>
            <g ref={r.flag}>
              <line
                x1={cup.x}
                y1={cup.y + hole.ry * 0.25}
                x2={cup.x}
                y2={cup.y - flagH}
                stroke="#f4f1e6"
                strokeWidth={3.2 * k}
                strokeLinecap="round"
              />
              <line
                x1={cup.x + 0.9 * k}
                y1={cup.y + hole.ry * 0.25}
                x2={cup.x + 0.9 * k}
                y2={cup.y - flagH}
                stroke="#9aa39b"
                strokeWidth={1.1 * k}
              />
              <path
                className="flag-wave"
                d={`M ${cup.x + 1.5 * k} ${cup.y - flagH}
                    C ${cup.x + flagW * 0.35} ${cup.y - flagH - 6 * k}, ${cup.x + flagW * 0.65} ${cup.y - flagH + 6 * k}, ${cup.x + flagW} ${cup.y - flagH + 2 * k}
                    L ${cup.x + flagW} ${cup.y - flagH + flagHt}
                    C ${cup.x + flagW * 0.65} ${cup.y - flagH + flagHt + 4 * k}, ${cup.x + flagW * 0.35} ${cup.y - flagH + flagHt - 8 * k}, ${cup.x + 1.5 * k} ${cup.y - flagH + flagHt - 2 * k} Z`}
                fill="#e4c766"
                stroke="#b8962a"
                strokeWidth={0.8 * k}
              />
            </g>

            {/* Ball */}
            <g ref={r.ballWrap}>
              <g ref={r.ball} transform={`translate(${g.start.x} ${g.start.y})`}>
                <ellipse
                  ref={r.ballShadow}
                  cx={ballR * 0.45}
                  cy={-ballR * 0.05}
                  rx={ballR * 1.05}
                  ry={ballR * 0.4}
                  fill="#04160c"
                  fillOpacity="0.4"
                  filter="url(#putt-soft)"
                />
                <circle cx="0" cy={-ballR * 0.85} r={ballR} fill="#f7f7f2" />
                <circle cx="0" cy={-ballR * 0.85} r={ballR} fill="url(#putt-dimples)" />
                <circle cx="0" cy={-ballR * 0.85} r={ballR} fill="url(#putt-ball-shade)" />
                <circle ref={r.ballDark} cx="0" cy={-ballR * 0.85} r={ballR * 1.02} fill="#020a06" opacity="0" />
              </g>
            </g>
          </svg>
        </div>

        {/* Hero copy */}
        <div ref={r.copy} className="absolute inset-x-0 top-0 will-change-transform">
          <div className="max-w-6xl mx-auto px-6 pt-[11vh]">{children}</div>
        </div>

        {/* Distance to the pin */}
        <div
          ref={r.hud}
          className="hidden sm:block absolute right-8 bottom-8 rounded-xl bg-pine-deep/45 backdrop-blur-sm border border-cream/10 px-4 py-3 text-cream"
        >
          <p className="text-[10px] uppercase tracking-[0.22em] text-cream/60">To the pin</p>
          <span ref={r.hudValue} className="font-display text-2xl font-semibold tabular-nums">
            {PUTT_FEET} ft
          </span>
        </div>

        {/* Scroll cue */}
        {!reduced && (
          <div
            ref={r.cue}
            className="absolute left-1/2 -translate-x-1/2 bottom-6 flex flex-col items-center gap-2 text-cream/80 pointer-events-none"
          >
            <span className="text-[11px] uppercase tracking-[0.25em]">Scroll to putt</span>
            <span className="cue-roll block w-3 h-3 rounded-full bg-cream shadow-[0_2px_4px_rgba(0,0,0,0.35)]" />
          </div>
        )}

        {/* The cup opening into the next screen */}
        <div ref={r.reveal} className="absolute inset-0 bg-pine" style={{ visibility: 'hidden' }}>
          <div
            className="absolute inset-0 opacity-60"
            style={{
              background: `radial-gradient(ellipse at ${cup.x}px ${cup.y}px, rgba(63,138,87,0.25), transparent 60%)`,
            }}
          />
          <div className="absolute inset-x-0 bottom-0">
            <div ref={r.title} className="max-w-6xl mx-auto px-4 sm:px-6 pb-10" style={{ opacity: 0 }}>
              {reveal}
            </div>
          </div>
        </div>
        {/* The white cup liner rushing past */}
        <div
          ref={r.ring}
          className="absolute rounded-[50%] border-cream pointer-events-none"
          style={{ borderStyle: 'solid', visibility: 'hidden' }}
        />
      </div>
    </div>
  )
}

/** The static green: light, mowing stripes, grain and green-reading contours. */
function GreenBackdrop({ g }: { g: Layout }) {
  const { W, H, portrait } = g
  const stripe = Math.max(60, W * 0.065)
  const crown = portrait ? { x: W * 0.45, y: H * 0.3 } : { x: W * 0.5, y: H * 0.22 }
  const contours = Array.from({ length: 8 }, (_, i) => (i + 1) * Math.max(W, H) * 0.1)

  return (
    <svg className="absolute inset-0" width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden>
      <defs>
        <radialGradient id="putt-sun" cx="22%" cy="12%" r="100%">
          <stop offset="0" stopColor="#5aa36a" />
          <stop offset="0.55" stopColor="#2f7044" />
          <stop offset="1" stopColor="#1a462b" />
        </radialGradient>
        <pattern
          id="putt-stripes"
          width={stripe * 2}
          height="10"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(-24)"
        >
          <rect width={stripe} height="10" fill="#ffffff" opacity="0.05" />
        </pattern>
        <filter id="putt-grain" x="0" y="0" width="100%" height="100%">
          <feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2" stitchTiles="stitch" />
          <feColorMatrix type="saturate" values="0" />
        </filter>
        <radialGradient id="putt-vignette" cx="50%" cy="45%" r="75%">
          <stop offset="0.55" stopColor="#03120a" stopOpacity="0" />
          <stop offset="1" stopColor="#03120a" stopOpacity="0.6" />
        </radialGradient>
      </defs>
      <rect width={W} height={H} fill="url(#putt-sun)" />
      <rect width={W} height={H} fill="url(#putt-stripes)" />
      <rect width={W} height={H} filter="url(#putt-grain)" opacity="0.07" style={{ mixBlendMode: 'overlay' }} />
      <g transform={`rotate(-9 ${crown.x} ${crown.y})`} fill="none" stroke="#f6f1e3">
        {contours.map((rx, i) => (
          <ellipse
            key={i}
            cx={crown.x}
            cy={crown.y}
            rx={rx}
            ry={rx * 0.4}
            strokeOpacity={0.1 - i * 0.008}
            strokeWidth="1.2"
            strokeDasharray={i % 2 ? '5 9' : undefined}
          />
        ))}
      </g>
      <rect width={W} height={H} fill="url(#putt-vignette)" />
    </svg>
  )
}
