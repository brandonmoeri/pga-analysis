interface Props {
  label: string
  probability: number
  color: 'green' | 'yellow' | 'red'
}

const COLOR_MAP = {
  green: { fill: 'from-fairway to-turf', text: 'text-fairway' },
  yellow: { fill: 'from-gold to-gold-light', text: 'text-gold-dark' },
  red: { fill: 'from-flag to-[#d9584c]', text: 'text-flag' },
}

/** A probability bar with a golf ball rolling out to the value. */
export default function ProbabilityBar({ label, probability, color }: Props) {
  const pct = Math.min(100, Math.max(0, probability * 100))
  const c = COLOR_MAP[color]

  return (
    <div>
      <div className="flex items-baseline justify-between mb-2">
        <span className="text-sm font-medium text-pine/70">{label}</span>
        <span className={`font-display text-2xl font-semibold tabular-nums ${c.text}`}>
          {pct.toFixed(1)}
          <span className="text-base">%</span>
        </span>
      </div>
      <div className="relative h-2.5 rounded-full bg-sand/60">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${c.fill} transition-[width] duration-700 ease-out`}
          style={{ width: `${pct}%` }}
        />
        <span
          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-4 h-4 rounded-full bg-white border border-sand-dark/60 shadow-[0_2px_4px_rgba(15,46,34,0.3)] transition-[left] duration-700 ease-out"
          style={{ left: `${pct}%` }}
        />
      </div>
    </div>
  )
}
