import { useState } from 'react'
import { useApi } from '../hooks/useApi'
import { getTournamentRankings } from '../services/api'
import PageHeader from '../components/PageHeader'
import RankingTable from '../components/RankingTable'

export default function Rankings() {
  const [tournament, setTournament] = useState('masters_2024')
  const [courses, setCourses] = useState(['augusta_national'])
  const rankingsApi = useApi(() =>
    getTournamentRankings(tournament, courses, 50)
  )

  const handleGetRankings = () => {
    rankingsApi.execute()
  }

  return (
    <div className="page">
      <PageHeader
        eyebrow="Tournament rankings"
        title="Leaderboard"
        subtitle="Rank the field by how well each player's game fits the courses in play."
      />

      <div className="card">
        <div className="grid sm:grid-cols-2 gap-4 mb-6">
          <div>
            <label className="field-label">Tournament</label>
            <input
              type="text"
              value={tournament}
              onChange={(e) => setTournament(e.target.value)}
              className="input"
              placeholder="e.g., masters_2024"
            />
          </div>
          <div>
            <label className="field-label">Course(s)</label>
            <input
              type="text"
              value={courses.join(', ')}
              onChange={(e) => setCourses(e.target.value.split(',').map(c => c.trim()))}
              className="input"
              placeholder="e.g., augusta_national"
            />
          </div>
        </div>
        <button onClick={handleGetRankings} className="btn-primary">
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
