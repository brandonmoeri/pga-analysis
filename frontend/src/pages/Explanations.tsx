import { useState } from 'react'
import { useApi } from '../hooks/useApi'
import { getExplanation, getFeatureImportance } from '../services/api'
import SearchSelect from '../components/SearchSelect'
import PageHeader from '../components/PageHeader'
import DemoBanner from '../components/DemoBanner'
import FeatureImportance from '../components/FeatureImportance'
import { useLookupOptions } from '../hooks/useLookupOptions'

export default function Explanations() {
  const [playerID, setPlayerID] = useState('')
  const [courseID, setCourseID] = useState('')
  const explanationApi = useApi(() =>
    getExplanation(playerID, courseID, 10)
  )
  const importanceApi = useApi(() => getFeatureImportance(15))
  const options = useLookupOptions()

  const handleExplain = () => {
    explanationApi.execute()
  }

  const handleGetImportance = () => {
    importanceApi.execute()
  }

  const local: Array<{ feature: string; value: number }> = (
    explanationApi.data?.local_explanation?.top_features ?? []
  ).map((f: any) => ({ feature: f.feature, value: f.shap_value ?? f.importance }))
  const maxAbs = Math.max(...local.map((f) => Math.abs(f.value)), 1e-9)

  return (
    <div className="page">
      <PageHeader
        eyebrow="Model explanations"
        title="Read the model"
        subtitle="See which stats push a prediction up or down for one player, and what matters most across the tour."
      />

      <DemoBanner>
        Feature contributions and importance on this page are placeholder values.
      </DemoBanner>

      {/* Local Explanation */}
      <section className="space-y-4">
        <h2 className="text-2xl font-semibold">One player, one course</h2>
        <div className="card">
          {options.error && <p className="text-sm text-flag mb-4">{options.error}</p>}
          <div className="grid sm:grid-cols-2 gap-4 mb-6">
            <SearchSelect
              label="Player"
              options={options.players}
              value={playerID}
              onChange={setPlayerID}
              placeholder="Search players, e.g. Scottie Scheffler"
              loading={options.loading}
            />
            <SearchSelect
              label="Course"
              options={options.courses}
              value={courseID}
              onChange={setCourseID}
              placeholder="Search courses, e.g. Augusta"
              loading={options.loading}
            />
          </div>
          <button
            onClick={handleExplain}
            disabled={explanationApi.loading || !playerID || !courseID}
            className="btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {explanationApi.loading ? 'Loading…' : 'Explain prediction'}
          </button>
        </div>

        {local.length > 0 && (
          <div className="card">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-5">
              <h3 className="card-title">Top contributing features</h3>
              <p className="text-xs text-pine/50">
                <span className="text-fairway font-semibold">Green</span> helps the prediction,{' '}
                <span className="text-flag font-semibold">red</span> hurts it
              </p>
            </div>
            <ul className="space-y-3">
              {local.map((f) => {
                const w = (Math.abs(f.value) / maxAbs) * 50
                const positive = f.value >= 0
                return (
                  <li key={f.feature} className="grid sm:grid-cols-[minmax(0,14rem)_1fr_5rem] items-center gap-x-4 gap-y-1">
                    <span className="text-sm font-medium truncate">{f.feature}</span>
                    <div className="relative h-2.5 rounded-full bg-sand/50">
                      <span className="absolute left-1/2 top-[-3px] bottom-[-3px] w-px bg-pine/25" />
                      <div
                        className={`absolute top-0 h-full rounded-full ${positive ? 'bg-fairway' : 'bg-flag'}`}
                        style={positive ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }}
                      />
                    </div>
                    <span className={`text-sm tabular-nums text-right ${positive ? 'text-fairway' : 'text-flag'}`}>
                      {positive ? '+' : ''}
                      {f.value.toFixed(4)}
                    </span>
                  </li>
                )
              })}
            </ul>
          </div>
        )}

        {explanationApi.error && (
          <div className="card border-flag/30 bg-flag/5">
            <p className="text-flag text-sm">Error: {explanationApi.error.message}</p>
          </div>
        )}
      </section>

      {/* Global Feature Importance */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <h2 className="text-2xl font-semibold">Across the tour</h2>
          <button onClick={handleGetImportance} className="btn-primary">
            {importanceApi.loading ? 'Loading…' : 'Get feature importance'}
          </button>
        </div>

        {importanceApi.data && Array.isArray(importanceApi.data) && (
          <FeatureImportance features={importanceApi.data} />
        )}
      </section>
    </div>
  )
}
