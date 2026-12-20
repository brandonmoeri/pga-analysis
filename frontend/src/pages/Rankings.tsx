import { useEffect, useMemo, useRef, useState } from 'react'
import { useApi } from '../hooks/useApi'
import { useLookupOptions } from '../hooks/useLookupOptions'
import { getTournamentRankings, type RankingSort } from '../services/api'
import PageHeader from '../components/PageHeader'
import RankingTable from '../components/RankingTable'
import SearchSelect from '../components/SearchSelect'

const SORTS: { value: RankingSort; label: string; help: string }[] = [
  {
    value: 'predicted_sg',
    label: 'Best expected',
    help: 'Predicted strokes gained: who should play best here. Mostly reflects overall form.',
  },
  {
    value: 'course_fit',
    label: 'Best suited',
    help: "Course fit: who this course suits more than their usual level, whatever that level is.",
  },
]

export default function Rankings() {
  const options = useLookupOptions()
  const [tournament, setTournament] = useState('')
  const [courses, setCourses] = useState<string[]>([])
  const [sortBy, setSortBy] = useState<RankingSort>('predicted_sg')
  const rankingsApi = useApi(() =>
    getTournamentRankings(tournament.trim() || 'Custom field', courses, 50, sortBy)
  )

  // Re-rank when the sort changes after a ranking is shown.
  const shown = useRef(false)
  shown.current = rankingsApi.data != null
  useEffect(() => {
    if (shown.current && courses.length > 0) rankingsApi.execute()
  }, [sortBy])

  const labelFor = (id: string) => options.courses.find((c) => c.value === id)?.label ?? id
  // Hide courses already picked so they can't be added twice.
  const remaining = useMemo(
    () => options.courses.filter((c) => !courses.includes(c.value)),
    [options.courses, courses]
  )

  const addCourse = (id: string) => {
    if (id && !courses.includes(id)) setCourses([...courses, id])
  }
  const removeCourse = (id: string) => setCourses(courses.filter((c) => c !== id))

  const handleGetRankings = () => {
    if (courses.length > 0) rankingsApi.execute()
  }

  return (
    <div className="page">
      <PageHeader
        eyebrow="Tournament rankings"
        title="Leaderboard"
        subtitle="Rank the field by who should play best on the courses in play, or by who those courses suit most."
      />

      <div className="card">
        {options.error && <p className="text-sm text-flag mb-4">{options.error}</p>}
        <div className="grid sm:grid-cols-2 gap-4 mb-6">
          <div>
            <label className="field-label" htmlFor="tournament-name">
              Tournament name <span className="normal-case tracking-normal text-pine/40">(optional)</span>
            </label>
            <input
              id="tournament-name"
              type="text"
              value={tournament}
              onChange={(e) => setTournament(e.target.value)}
              className="input"
              placeholder="e.g. The Memorial"
            />
          </div>
          <div>
            <SearchSelect
              label="Course(s)"
              options={remaining}
              value=""
              onChange={addCourse}
              placeholder={courses.length ? 'Add another course' : 'Search courses, e.g. Augusta'}
              loading={options.loading}
              clearOnSelect
            />
            {courses.length > 0 && (
              <ul className="flex flex-wrap gap-2 mt-3">
                {courses.map((id) => (
                  <li
                    key={id}
                    className="inline-flex items-center gap-1.5 bg-fairway/10 text-fairway text-sm rounded-full pl-3 pr-1 py-1"
                  >
                    <span>{labelFor(id)}</span>
                    <button
                      type="button"
                      onClick={() => removeCourse(id)}
                      aria-label={`Remove ${labelFor(id)}`}
                      className="w-5 h-5 rounded-full grid place-items-center hover:bg-fairway/20"
                    >
                      ×
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
        <fieldset className="mb-6">
          <legend className="field-label">Rank by</legend>
          <div className="inline-flex rounded-full bg-sand/50 p-1" role="radiogroup">
            {SORTS.map((s) => (
              <button
                key={s.value}
                type="button"
                role="radio"
                aria-checked={sortBy === s.value}
                onClick={() => setSortBy(s.value)}
                className={`px-4 py-1.5 text-sm rounded-full transition ${
                  sortBy === s.value ? 'bg-pine text-cream shadow-sm' : 'text-pine/70 hover:text-pine'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>
          <p className="text-xs text-pine/55 mt-2">{SORTS.find((s) => s.value === sortBy)?.help}</p>
        </fieldset>
        <button
          onClick={handleGetRankings}
          disabled={rankingsApi.loading || courses.length === 0}
          className="btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {rankingsApi.loading ? 'Loading…' : 'Get rankings'}
        </button>
      </div>

      {rankingsApi.data?.aggregate_ranking && (
        <section className="space-y-4">
          <h2 className="text-2xl font-semibold">Top of the board</h2>
          <RankingTable players={rankingsApi.data.aggregate_ranking.slice(0, 25)} sortBy={rankingsApi.data.sort_by} />
        </section>
      )}

      {rankingsApi.error && (
        <div className="card border-flag/30 bg-flag/5">
          <p className="text-flag text-sm">Error: {rankingsApi.error.message}</p>
        </div>
      )}
    </div>
  )
}
