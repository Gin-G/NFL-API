import { useQuery } from '@tanstack/react-query'
import { apiClient } from './client'
import type {
  RostersResponse,
  PlayerStatsResponse,
  PlayerDetailResponse,
  PlayerBreakdownResponse,
} from './types'

export function useRosters(season: number, team?: string, position?: string, week?: number) {
  return useQuery({
    queryKey: ['rosters', season, team, position, week],
    queryFn: async () => {
      const params: Record<string, string | number> = { season }
      if (team) params.team = team
      if (position) params.position = position
      if (week !== undefined) params.week = week
      const { data } = await apiClient.get<RostersResponse>('/players/rosters', { params })
      return data
    },
    staleTime: 1000 * 60 * 10,
  })
}

export function usePlayerStats(
  season: number,
  position?: string,
  team?: string,
  week?: number,
  playerId?: string
) {
  return useQuery({
    queryKey: ['playerStats', season, position, team, week, playerId],
    queryFn: async () => {
      const params: Record<string, string | number> = { season }
      if (position) params.position = position
      if (team) params.team = team
      if (week !== undefined) params.week = week
      if (playerId) params.player_id = playerId
      const { data } = await apiClient.get<PlayerStatsResponse>('/players/stats', { params })
      return data
    },
    staleTime: 1000 * 60 * 5,
  })
}

export function usePlayerDetail(playerId: string, season: number) {
  return useQuery({
    queryKey: ['playerDetail', playerId, season],
    queryFn: async () => {
      const { data } = await apiClient.get<PlayerDetailResponse>(`/players/${playerId}`, {
        params: { season },
      })
      return data
    },
    enabled: !!playerId,
  })
}

export function usePlayerBreakdown(playerId: string | null, season: number) {
  return useQuery({
    queryKey: ['playerBreakdown', playerId, season],
    queryFn: async () => {
      const { data } = await apiClient.get<PlayerBreakdownResponse>(
        `/players/${playerId}/breakdown`,
        { params: { season } },
      )
      return data
    },
    enabled: !!playerId,
    staleTime: 1000 * 60 * 30,
  })
}
