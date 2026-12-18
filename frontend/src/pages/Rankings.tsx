import { useMemo, useState } from 'react'
import { useApi } from '../hooks/useApi'
import { useLookupOptions } from '../hooks/useLookupOptions'
import { getTournamentRankings } from '../services/api'
import PageHeader from '../components/PageHeader'
import DemoBanner from '../components/DemoBanner'
import RankingTable from '../components/RankingTable'
import SearchSelect from '../components/SearchSelect'

export default function Rankings() {
  const options = useLookupOptions()
  const [tournament, setTournament] = useState('')
  const [courses, setCourses] = useState<string[]>([])
  const rankingsApi = useApi(() =>
    getTournamentRankings(tournament.trim() || 'Custom field', courses, 50)
  )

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
        subtitle="Rank the field by how well each player's game fits the courses in play."
      />

      <DemoBanner>
        The leaderboard uses a placeholder field (player_1 to player_150) with randomly generated fit scores.
      </DemoBanner>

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
          <RankingTable players={rankingsApi.data.aggregate_ranking.slice(0, 25)} />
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
