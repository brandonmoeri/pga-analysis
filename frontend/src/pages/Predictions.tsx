import { useState } from 'react'
import { useApi } from '../hooks/useApi'
import { predictPlayerOutcome } from '../services/api'
import PredictionForm from '../components/PredictionForm'
import ProbabilityBar from '../components/ProbabilityBar'
import PageHeader from '../components/PageHeader'
import DemoBanner from '../components/DemoBanner'

function Tile({ label, children, note }: { label: string; children: React.ReactNode; note?: string }) {
  return (
    <div className="px-5 py-4">
      <p className="text-[11px] font-semibold uppercase tracking-wider text-pine/50">{label}</p>
      <p className="font-display text-2xl font-semibold tabular-nums mt-1">{children}</p>
      {note && <p className="text-xs text-pine/45 mt-0.5">{note}</p>}
    </div>
  )
}

const signed = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`

export default function Predictions() {
  const [selectedPlayer, setSelectedPlayer] = useState('')
  const [selectedCourse, setSelectedCourse] = useState('')
  const predictionApi = useApi(() =>
    predictPlayerOutcome(selectedPlayer, selectedCourse)
  )

  const handlePredict = () => {
    if (selectedPlayer && selectedCourse) {
      predictionApi.execute()
    }
  }

  const data = predictionApi.data

  return (
    <div className="page">
      <PageHeader
        eyebrow="Player outcome"
        title="Predictions"
        subtitle="Pick a player and a course to see how well their game fits and how likely they are to contend."
      />

      <DemoBanner>
        Probabilities and fit scores on this page are randomly generated and change every time you click Predict.
      </DemoBanner>

      <PredictionForm
        player={selectedPlayer}
        course={selectedCourse}
        onPlayerChange={setSelectedPlayer}
        onCourseChange={setSelectedCourse}
        onSubmit={handlePredict}
        loading={predictionApi.loading}
      />

      {data && (
        <div className="card p-0 overflow-hidden">
          {/* Scorecard header */}
          <div className="bg-pine text-cream px-6 py-5 flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="eyebrow text-gold-light">Player outcome prediction</p>
              <h2 className="text-3xl font-semibold mt-1">{data.player_id}</h2>
              <p className="text-cream/60 text-sm mt-0.5">at {data.course_id}</p>
            </div>
            <div className="text-right">
              <p className="text-[11px] uppercase tracking-wider text-cream/50">Confidence</p>
              <p className="font-display text-3xl font-semibold tabular-nums text-gold-light">
                {(data.confidence * 100).toFixed(1)}%
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-3 divide-x divide-sand border-b border-sand bg-cream/40">
            {data.fit_score != null && (
              <Tile label="Course fit" note="strokes vs. field">
                <span className={data.fit_score >= 0 ? 'text-fairway' : 'text-flag'}>
                  {signed(data.fit_score)}
                </span>
              </Tile>
            )}
            {data.course_history && (
              <>
                <Tile label="SG at course" note="historical average">
                  <span className={data.course_history.sg_avg >= 0 ? 'text-fairway' : 'text-flag'}>
                    {signed(data.course_history.sg_avg)}
                  </span>
                </Tile>
                <Tile label="Appearances" note="starts at this course">
                  {data.course_history.appearances}
                </Tile>
              </>
            )}
          </div>

          <div className="p-6">
            <h3 className="card-title mb-5">Tournament outcomes</h3>
            <div className="grid md:grid-cols-3 gap-6">
              <ProbabilityBar label="Make cut" probability={data.outcome_probabilities.make_cut} color="green" />
              <ProbabilityBar label="Top 10" probability={data.outcome_probabilities.top_10} color="yellow" />
              <ProbabilityBar label="Win" probability={data.outcome_probabilities.win} color="red" />
            </div>
          </div>
        </div>
      )}

      {predictionApi.error && (
        <div className="card border-flag/30 bg-flag/5">
          <p className="text-flag text-sm">Error: {predictionApi.error.message}</p>
        </div>
      )}
    </div>
  )
}
