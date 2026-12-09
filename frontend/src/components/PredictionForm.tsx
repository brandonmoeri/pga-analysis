import SearchSelect from './SearchSelect'
import { useLookupOptions } from '../hooks/useLookupOptions'

interface Props {
  player: string
  course: string
  onPlayerChange: (player: string) => void
  onCourseChange: (course: string) => void
  onSubmit: () => void
  loading: boolean
}

export default function PredictionForm({
  player,
  course,
  onPlayerChange,
  onCourseChange,
  onSubmit,
  loading,
}: Props) {
  const options = useLookupOptions()

  return (
    <div className="card">
      <h2 className="text-2xl font-semibold mb-6">Make a Prediction</h2>
      {options.error && <p className="text-sm text-red-600 mb-4">{options.error}</p>}
      <div className="grid grid-cols-2 gap-4 mb-6">
        <SearchSelect
          label="Player"
          options={options.players}
          value={player}
          onChange={onPlayerChange}
          placeholder="Search players, e.g. Scottie Scheffler"
          loading={options.loading}
        />
        <SearchSelect
          label="Course"
          options={options.courses}
          value={course}
          onChange={onCourseChange}
          placeholder="Search courses, e.g. Augusta"
          loading={options.loading}
        />
      </div>
      <button
        onClick={onSubmit}
        disabled={loading || !player || !course}
        className="btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
      >
        {loading ? 'Predicting...' : 'Get Prediction'}
      </button>
    </div>
  )
}
