interface Feature {
  feature: string
  importance: number
}

interface Props {
  features: Feature[]
}

export default function FeatureImportance({ features }: Props) {
  const maxImportance = Math.max(...features.map((f) => f.importance), 0.0001)

  return (
    <div className="card">
      <ol className="space-y-4">
        {features.map((feature, i) => (
          <li key={feature.feature} className="grid grid-cols-[1.75rem_1fr_auto] items-center gap-3">
            <span className="font-display text-pine/40 tabular-nums">{i + 1}</span>
            <div>
              <p className="text-sm font-medium mb-1.5">{feature.feature}</p>
              <div className="h-1.5 rounded-full bg-sand/60 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-fairway to-turf"
                  style={{ width: `${(feature.importance / maxImportance) * 100}%` }}
                />
              </div>
            </div>
            <span className="text-sm tabular-nums text-pine/70 w-14 text-right">
              {(feature.importance * 100).toFixed(1)}%
            </span>
          </li>
        ))}
      </ol>
    </div>
  )
}
