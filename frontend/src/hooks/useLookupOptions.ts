import { useEffect, useState } from 'react'
import { getCourses, getPlayers } from '../services/api'
import type { SearchOption } from '../components/SearchSelect'

interface LookupOptions {
  players: SearchOption[]
  courses: SearchOption[]
  loading: boolean
  error: string | null
}

// Fetched once per page load and shared by every page that needs them.
let cache: Promise<{ players: SearchOption[]; courses: SearchOption[] }> | null = null

function load() {
  if (!cache) {
    cache = Promise.all([getPlayers(), getCourses()])
      .then(([p, c]) => ({
        players: p.players.map((player) => ({ value: player.id, label: player.name })),
        courses: c.courses.map((course) => ({ value: course.id, label: course.name })),
      }))
      .catch((err) => {
        cache = null // allow a retry on the next mount
        throw err
      })
  }
  return cache
}

export function useLookupOptions(): LookupOptions {
  const [state, setState] = useState<LookupOptions>({
    players: [],
    courses: [],
    loading: true,
    error: null,
  })

  useEffect(() => {
    let live = true
    load()
      .then((data) => live && setState({ ...data, loading: false, error: null }))
      .catch(
        () =>
          live &&
          setState({
            players: [],
            courses: [],
            loading: false,
            error: 'Could not load players and courses. Is the API running?',
          })
      )
    return () => {
      live = false
    }
  }, [])

  return state
}
