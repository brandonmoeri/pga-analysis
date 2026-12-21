import { useEffect } from 'react'
import { Link } from 'react-router-dom'
import { useApi } from '../hooks/useApi'
import { getHealth, getDataInfo, getFeatureImportance } from '../services/api'
import PuttHero, { usePrefersReducedMotion } from '../components/PuttHero'
import { DATA_AS_OF } from '../dataAsOf'

function ClubhouseHeading() {
  return (
    <div className="space-y-3 text-cream">
      <p className="eyebrow text-gold-light">The Clubhouse</p>
      <h2 className="text-4xl md:text-6xl font-semibold tracking-tight">Tour data at a glance</h2>
      <p className="text-cream/65 max-w-xl">
        What the model knows, how healthy it is, and the stats that move the needle most.
      </p>
    </div>
  )
}

function Stat({ label, value, loading, children }: {
  label: string
  value?: React.ReactNode
  loading: boolean
  children?: React.ReactNode
}) {
  return (
    <div className="card p-5">
      <p className="text-xs font-semibold uppercase tracking-wider text-pine/50">{label}</p>
      {loading ? (
        <div className="mt-2 h-9 w-20 rounded bg-sand/60 animate-pulse" />
      ) : (
        <p className="stat-value mt-1">{value ?? '—'}</p>
      )}
      {children}
    </div>
  )
}

const SHOTS = [
  {
    to: '/predictions',
    title: 'Predict a player',
    body: 'Cut, top-10 and win odds for any player at any course.',
  },
  {
    to: '/rankings',
    title: 'Build a leaderboard',
    body: 'Rank the field by who should play best, or by who the courses suit most.',
  },
  {
    to: '/explanations',
    title: 'Read the model',
    body: 'See which stats drive each prediction, and by how much.',
  },
]

export default function Dashboard() {
  const reduced = usePrefersReducedMotion()
  const healthApi = useApi(() => getHealth())
  const dataApi = useApi(() => getDataInfo())
  const featuresApi = useApi(() => getFeatureImportance(5))

  useEffect(() => {
    healthApi.execute()
    dataApi.execute()
    featuresApi.execute()
  }, [])

  const modelsLoaded = healthApi.data
    ? Object.values(healthApi.data.models || {}).filter(Boolean).length
    : undefined
  const features: Array<{ feature: string; importance: number }> = Array.isArray(featuresApi.data)
    ? featuresApi.data
    : []
  const maxImportance = Math.max(...features.map((f) => f.importance), 0.0001)
  const healthy = healthApi.data?.status === 'healthy' || healthApi.data?.status === 'ok'

  return (
    <>
      <PuttHero reveal={<ClubhouseHeading />}>
        <div className="max-w-xl text-cream [text-shadow:0_2px_24px_rgba(4,22,12,0.45)]">
          <p className="eyebrow text-gold-light">Course fit · Strokes gained · Win odds</p>
          <h1 className="mt-4 text-5xl md:text-7xl font-semibold leading-[1.02] tracking-tight">
            Read the green before you putt.
          </h1>
          <p className="mt-5 text-lg text-cream/80 max-w-md">
            Predicted strokes gained and course fit for every player in the field, with make-cut,
            top-10 and win probabilities you can actually explain.
          </p>
          <p className="mt-3 text-sm font-medium text-gold-light">{DATA_AS_OF}</p>
          <div className="mt-8 flex flex-wrap gap-3 [text-shadow:none]">
            <Link to="/predictions" className="btn-primary bg-gold-light text-pine hover:bg-cream">
              Make a prediction
            </Link>
            <Link to="/rankings" className="btn-secondary bg-cream/10 text-cream hover:bg-cream/20 backdrop-blur-sm">
              View leaderboard
            </Link>
          </div>
        </div>
      </PuttHero>

      <section className="bg-pine pb-20">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 space-y-6">
          {reduced && (
            <div className="pt-16 pb-4">
              <ClubhouseHeading />
            </div>
          )}

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <Stat label="Players tracked" value={dataApi.data?.players} loading={dataApi.loading} />
            <Stat label="Courses" value={dataApi.data?.courses} loading={dataApi.loading} />
            <Stat
              label="Models loaded"
              value={modelsLoaded !== undefined ? `${modelsLoaded}/4` : undefined}
              loading={healthApi.loading}
            />
            <Stat
              label="API status"
              value={
                healthApi.error ? (
                  'Offline'
                ) : healthApi.data ? (
                  <span className="capitalize">{healthApi.data.status}</span>
                ) : undefined
              }
              loading={healthApi.loading}
            >
              {(healthApi.data || healthApi.error) && (
                <span className="mt-2 inline-flex items-center gap-1.5 text-xs text-pine/60">
                  <span
                    className={`w-2 h-2 rounded-full ${
                      healthApi.error ? 'bg-flag' : healthy ? 'bg-turf' : 'bg-gold'
                    }`}
                  />
                  {healthApi.error ? healthApi.error.message : 'Responding'}
                </span>
              )}
            </Stat>
          </div>

          <div className="grid lg:grid-cols-5 gap-4">
            <div className="card lg:col-span-3">
              <div className="flex items-baseline justify-between mb-5">
                <h3 className="card-title">Top predictive features</h3>
                <span className="text-xs text-pine/50">Share of model importance</span>
              </div>
              {featuresApi.loading ? (
                <div className="space-y-4">
                  {[0, 1, 2, 3, 4].map((i) => (
                    <div key={i} className="h-6 rounded bg-sand/50 animate-pulse" />
                  ))}
                </div>
              ) : featuresApi.error ? (
                <p className="text-flag text-sm">Error: {featuresApi.error.message}</p>
              ) : (
                <ol className="space-y-4">
                  {features.map((f, i) => (
                    <li key={f.feature} className="grid grid-cols-[1.5rem_1fr_auto] items-center gap-3">
                      <span className="font-display text-pine/40 tabular-nums">{i + 1}</span>
                      <div>
                        <p className="text-sm font-medium mb-1.5">{f.feature}</p>
                        <div className="h-1.5 rounded-full bg-sand/60 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-fairway to-turf"
                            style={{ width: `${(f.importance / maxImportance) * 100}%` }}
                          />
                        </div>
                      </div>
                      <span className="text-sm tabular-nums text-pine/70 w-14 text-right">
                        {(f.importance * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ol>
              )}
            </div>

            <div className="card lg:col-span-2 flex flex-col">
              <h3 className="card-title mb-4">Pick your shot</h3>
              <div className="flex-1 flex flex-col divide-y divide-sand">
                {SHOTS.map((s) => (
                  <Link key={s.to} to={s.to} className="group py-3.5 first:pt-0 last:pb-0 flex items-center gap-3">
                    <div className="flex-1">
                      <p className="font-medium group-hover:text-fairway transition">{s.title}</p>
                      <p className="text-sm text-pine/55">{s.body}</p>
                    </div>
                    <span className="text-pine/30 group-hover:text-fairway group-hover:translate-x-1 transition">
                      →
                    </span>
                  </Link>
                ))}
              </div>
            </div>
          </div>

          <p className="text-xs text-cream/45">
            {DATA_AS_OF}
            {dataApi.data?.last_updated && <> Files rebuilt {dataApi.data.last_updated}.</>}
          </p>
        </div>
      </section>
    </>
  )
}
