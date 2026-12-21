import type { PlayerRanking, RankingSort } from '../services/api'
import { DATA_AS_OF } from '../dataAsOf'

interface Props {
  players: PlayerRanking[]
  /** The score the list is ranked by; its column is highlighted. */
  sortBy: RankingSort
}

const signed = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`

function ScoreCell({ value, active }: { value: number; active: boolean }) {
  return (
    <td
      className={`px-5 py-3 text-right tabular-nums ${active ? 'font-semibold' : 'opacity-60'} ${
        value >= 0 ? 'text-fairway' : 'text-flag'
      }`}
    >
      {signed(value)}
    </td>
  )
}

/** Leaderboard-style table; the top three get a scorecard circle. */
export default function RankingTable({ players, sortBy }: Props) {
  const header = (key: RankingSort, label: string, title: string) => (
    <th
      className={`px-5 py-3 text-right font-semibold ${sortBy === key ? 'text-gold-light' : ''}`}
      title={title}
    >
      {label}
    </th>
  )
  return (
    <div className="card p-0 overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-pine text-cream/80">
            <tr className="text-[11px] uppercase tracking-[0.18em]">
              <th className="px-5 py-3 text-left font-semibold w-20">Pos</th>
              <th className="px-5 py-3 text-left font-semibold">Player</th>
              {header('predicted_sg', 'Predicted SG', 'Predicted strokes gained per round vs. the field')}
              {header('course_fit', 'Course fit', "Predicted SG here minus the player's own average across all courses")}
              <th className="px-5 py-3 text-right font-semibold">Win</th>
            </tr>
          </thead>
          <tbody>
            {players.map((player) => (
              <tr
                key={player.player_id}
                className="border-t border-sand/70 odd:bg-paper even:bg-cream/50 hover:bg-sand/40 transition"
              >
                <td className="px-5 py-3">
                  <span
                    className={`inline-flex items-center justify-center w-8 h-8 font-display font-semibold tabular-nums ${
                      player.rank <= 3 ? 'rounded-full border-2 border-flag text-flag' : 'text-pine/60'
                    }`}
                  >
                    {player.rank}
                  </span>
                </td>
                <td className="px-5 py-3 font-medium">{player.player_name ?? player.player_id}</td>
                <ScoreCell value={player.predicted_sg} active={sortBy === 'predicted_sg'} />
                <ScoreCell value={player.course_fit} active={sortBy === 'course_fit'} />
                <td className="px-5 py-3 text-right tabular-nums text-pine/60">
                  {(player.win_probability * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="px-5 py-3 border-t border-sand/70 text-xs text-pine/55">{DATA_AS_OF}</p>
    </div>
  )
}
