import axios from 'axios'

const API_BASE_URL = '/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Types
export interface PredictionRequest {
  player_id: string
  course_id: string
}

export interface OutcomeProbabilities {
  make_cut: number
  top_10: number
  win: number
}

export interface CourseHistory {
  sg_avg: number
  appearances: number
}

export interface PredictionResponse {
  player_id: string
  player_name?: string
  course_id: string
  /** Predicted strokes gained per round vs. the field: expected to play well here. */
  predicted_sg?: number
  /** predicted_sg minus the player's own mean across courses: suits this course more than usual. */
  course_fit?: number
  outcome_probabilities: OutcomeProbabilities
  confidence: number
  top_features: Array<{ feature: string; importance: number }>
  course_history?: CourseHistory
}

export type RankingSort = 'predicted_sg' | 'course_fit'

export interface RankingRequest {
  tournament_name: string
  courses: string[]
  aggregation_method?: string
  sort_by?: RankingSort
  top_n?: number
}

export interface PlayerRanking {
  rank: number
  player_id: string
  player_name?: string
  predicted_sg: number
  course_fit: number
  ranking_score: number
  win_probability: number
}

export interface RankingResponse {
  tournament_name: string
  course_id: string
  sort_by: RankingSort
  rankings: PlayerRanking[]
  aggregate_ranking?: PlayerRanking[]
}

export interface ExplanationRequest {
  player_id: string
  course_id: string
  top_n?: number
}

// API Methods
export const predictPlayerOutcome = async (
  playerID: string,
  courseID: string
): Promise<PredictionResponse> => {
  const response = await api.post('/predictions/player-outcome', {
    player_id: playerID,
    course_id: courseID,
  })
  return response.data
}

export const getTournamentRankings = async (
  tournamentName: string,
  courses: string[],
  topN: number = 50,
  sortBy: RankingSort = 'predicted_sg'
): Promise<RankingResponse> => {
  const response = await api.post('/rankings/tournament', {
    tournament_name: tournamentName,
    courses,
    top_n: topN,
    sort_by: sortBy,
  })
  return response.data
}

export const getPlayerCourseFits = async (playerID: string) => {
  const response = await api.get(`/rankings/player/${playerID}/course-fits`)
  return response.data
}

export const getExplanation = async (
  playerID: string,
  courseID: string,
  topN: number = 10
) => {
  const response = await api.post('/explanations/local', {
    player_id: playerID,
    course_id: courseID,
    top_n: topN,
  })
  return response.data
}

export const getFeatureImportance = async (topN: number = 15) => {
  const response = await api.get('/explanations/feature-importance', {
    params: { top_n: topN },
  })
  return response.data
}

export const updatePlayerStats = async () => {
  const response = await api.post('/data/update-stats')
  return response.data
}

export const getDataInfo = async () => {
  const response = await api.get('/data/info')
  return response.data
}

export const getHealth = async () => {
  const response = await api.get('/health')
  return response.data
}

export interface Course {
  id: string
  name: string
  par?: number
  yards?: number
}

export const getCourses = async (): Promise<{ total_courses: number; courses: Course[] }> => {
  const response = await api.get('/data/courses')
  return response.data
}

export interface Player {
  id: string
  name: string
}

export const getPlayers = async (): Promise<{ total_players: number; players: Player[] }> => {
  const response = await api.get('/data/players')
  return response.data
}

export default api