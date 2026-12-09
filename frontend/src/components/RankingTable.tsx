interface Player {
  rank: number
  player_id: string
  average_fit_score: number
  courses_analyzed: number
}

interface Props {
  players: Player[]
}

/** Leaderboard-style table; the top three get a scorecard circle. */
export default function RankingTable({ players }: Props) {
  return (
    <div className="card p-0 overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-pine text-cream/80">
            <tr className="text-[11px] uppercase tracking-[0.18em]">
              <th className="px-5 py-3 text-left font-semibold w-20">Pos</th>
              <th className="px-5 py-3 text-left font-semibold">Player</th>
              <th className="px-5 py-3 text-right font-semibold">Fit score</th>
              <th className="px-5 py-3 text-right font-semibold">Courses</th>
            </tr>
          </thead>
          <tbody>
            {players.map((player) => (
              <tr
                key={player.rank}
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
                <td className="px-5 py-3 font-medium">{player.player_id}</td>
                <td
                  className={`px-5 py-3 text-right tabular-nums font-semibold ${
                    player.average_fit_score >= 0 ? 'text-fairway' : 'text-flag'
                  }`}
                >
                  {player.average_fit_score >= 0 ? '+' : ''}
                  {player.average_fit_score.toFixed(2)}
                </td>
                <td className="px-5 py-3 text-right tabular-nums text-pine/60">{player.courses_analyzed}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
