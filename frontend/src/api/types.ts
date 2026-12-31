// ─── Teams ────────────────────────────────────────────────────────────────────

export interface Team {
  team_abbr: string
  team_name: string
  team_nick: string
  team_conf: string
  team_division: string
  team_color: string | null
  team_color2: string | null
  team_logo_espn: string | null
  team_logo_wikipedia: string | null
  team_wordmark: string | null
}

export interface TeamsResponse {
  status: string
  total_teams: number
  data: Team[]
}

export interface TeamDetailResponse {
  status: string
  data: Team | null
}

// ─── Schedules ────────────────────────────────────────────────────────────────

export interface Game {
  game_id: string | null
  season: number
  week: number
  game_type: string | null
  gameday: string | null
  weekday: string | null
  gametime: string | null
  away_team: string
  home_team: string
  away_score: number | null
  home_score: number | null
  location: string | null
  result: number | null
  overtime: number | null
  away_qb_name: string | null
  home_qb_name: string | null
  away_coach: string | null
  home_coach: string | null
  stadium: string | null
  spread_line: number | null
  total_line: number | null
  div_game: number | null
  roof: string | null
  surface: string | null
}

export interface SchedulesResponse {
  status: string
  season: number
  total_games: number
  data: Game[]
}

export interface WeeklyScheduleResponse {
  status: string
  season: number
  week: number
  games: Game[]
}

// ─── Players ─────────────────────────────────────────────────────────────────

export interface RosterPlayer {
  player_id: string
  player_name: string
  player_display_name: string | null
  position: string
  team: string
  jersey_number: number | null
  height: string | null
  weight: number | null
  college: string | null
  rookie_year: number | null
  headshot_url: string | null
  season: number
  week: number
}

export interface PlayerStat {
  player_id: string
  player_name: string
  player_display_name: string | null
  position: string
  recent_team: string
  season: number
  week: number
  completions: number | null
  attempts: number | null
  passing_yards: number | null
  passing_tds: number | null
  interceptions: number | null
  carries: number | null
  rushing_yards: number | null
  rushing_tds: number | null
  receptions: number | null
  targets: number | null
  receiving_yards: number | null
  receiving_tds: number | null
  fantasy_points: number | null
  fantasy_points_ppr: number | null
}

export interface PlayerGrade {
  player_name: string
  position: string
  numeric_grade: number | null
  letter_grade: string | null
  grade_category: string | null
  [key: string]: unknown
}

export interface RostersResponse {
  status: string
  season: number
  total_players: number
  data: RosterPlayer[]
}

export interface PlayerStatsResponse {
  status: string
  season: number
  total_records: number
  data: PlayerStat[]
  message?: string
}

export interface PlayerDetailResponse {
  status: string
  player_info: Partial<RosterPlayer>
  season_stats: PlayerStat[]
  games_played: number
}

export interface PlayerGradesResponse {
  status: string
  total_players?: number
  message?: string
  data: PlayerGrade[]
}

// ─── Coaches ─────────────────────────────────────────────────────────────────

export interface CoachSeason {
  season: number
  teams: string[]
  record: string
  wins: number
  losses: number
  ties?: number
  win_percentage: number
  games_coached: number
}

export interface Coach {
  name: string
  is_active: boolean
  seasons: CoachSeason[]
}

export interface CoachesResponse {
  status: string
  total_coaches: number
  data: Coach[]
}

export interface OffensiveAnalysis {
  team: string
  season: number
  qb_avg_grade: number | null
  rb_avg_grade: number | null
  wr_te_avg_grade: number | null
}

export interface DefensiveAnalysis {
  team: string
  season: number
  defense_avg_grade: number | null
  overall_avg_grade: number | null
  roster_tier: string | null
}

export interface CoachAnalysisResponse {
  status: string
  coach: string
  season: number | null
  seasons: CoachSeason[]
  offensive_analysis: Record<string, OffensiveAnalysis>
  defensive_analysis: Record<string, DefensiveAnalysis>
}

export interface CoachGradeEntry {
  season: number
  teams: string[]
  record: string
  win_percentage: number
  win_score: number
  win_letter_grade: string
  roster_quality_score?: number
  roster_quality_grade?: string
}

export interface CoachGradesResponse {
  status: string
  coach: string
  season: number | null
  grades: CoachGradeEntry[] | null
}

export interface CoachCompareResponse {
  status: string
  coaches: string[]
  season: number | null
  comparison_matrix: {
    win_percentage: Record<string, { score: number; letter_grade: string }>
  }
  detailed_data: Record<
    string,
    {
      seasons: CoachSeason[]
      overall_record: string
      overall_win_percentage: number
      win_score: number
      win_letter_grade: string
    }
  >
}

// ─── Coaching Staff (SportRadar) ──────────────────────────────────────────────

export interface StaffMember {
  team_abbr: string
  team_name: string
  head_coach: string | null
  offensive_coordinator: string | null
  defensive_coordinator: string | null
  special_teams_coordinator: string | null
}

export interface TeamStaffResponse {
  status: string
  configured: boolean
  total_teams?: number
  message?: string
  data: StaffMember[]
}

// ─── Coach Breakdown (PBP analytics) ─────────────────────────────────────────

export interface FormationEntry {
  plays: number
  pct_of_plays: number
  pass_rate: number | null
  avg_epa: number | null
  success_rate: number | null
}

export interface PersonnelEntry {
  plays: number
  pct_of_plays: number
  pass_rate: number | null
  avg_epa: number | null
  success_rate: number | null
  avg_yards: number | null
}

export interface RunLocationEntry {
  plays: number
  avg_yards: number | null
  avg_epa: number | null
  success_rate: number | null
}

export interface PassDirectionEntry {
  plays: number
  avg_epa: number | null
  success_rate: number | null
  avg_air_yards: number | null
}

export interface DefPersonnelEntry {
  plays: number
  pct_of_plays: number
  avg_epa_allowed: number | null
  opponent_success_rate: number | null
}

export interface FormationBreakdown {
  shotgun_rate: number | null
  no_huddle_rate: number | null
  play_action_rate: number | null
  formation_breakdown: Record<string, FormationEntry>
}

export interface RunScheme {
  total_runs: number
  inside_rate: number | null
  outside_rate: number | null
  by_location: Record<string, RunLocationEntry>
}

export interface PassDetail {
  avg_air_yards: number | null
  deep_pass_rate: number | null
  screen_rate: number | null
  intermediate_rate: number | null
  scramble_rate: number | null
  dropback_epa: number | null
  avg_yac: number | null
  by_direction: Record<string, PassDirectionEntry>
}

export interface DefenseScheme {
  blitz_rate: number | null
  avg_defenders_in_box: number | null
  blitz_epa_allowed: number | null
  non_blitz_epa_allowed: number | null
  qb_hit_rate: number | null
  sack_rate: number | null
  personnel_breakdown: Record<string, DefPersonnelEntry>
}

export interface SamplePlay {
  desc: string | null
  yards_gained: number | null
  epa: number | null
  week: number | null
  game_id: string | null
}

export interface BreakdownOffense {
  total_plays: number
  pass_rate: number | null
  pass_rate_by_down: Record<string, number | null>
  avg_epa_per_play: number | null
  red_zone_pass_rate: number | null
  fourth_down_attempts: number
  fourth_down_conversion_rate: number | null
  two_point_attempts: number
  two_point_success_rate: number | null
  third_down_conversion_rate: number | null
  formation: FormationBreakdown
  personnel: Record<string, PersonnelEntry>
  run_scheme: RunScheme
  passing: PassDetail
  fourth_down_sample: SamplePlay[]
  third_down_sample: SamplePlay[]
}

export interface BreakdownDefense {
  total_plays: number
  avg_epa_allowed_per_play: number | null
  third_down_stop_rate: number | null
  red_zone_td_rate_allowed: number | null
  sack_rate: number | null
  scheme: DefenseScheme
}

export interface CoachBreakdownEntry {
  season: number
  team: string
  offense: BreakdownOffense
  defense: BreakdownDefense
  strengths: string[]
  weaknesses: string[]
  tendencies: string[]
}

export interface CoachBreakdownResponse {
  status: string
  coach: string
  season: number | null
  data: CoachBreakdownEntry[]
  message?: string
}

// ─── Player Breakdown (PBP analytics) ────────────────────────────────────────

export interface DirectionEntry {
  attempts?: number
  carries?: number
  targets?: number
  epa: number | null
  pct: number | null
}

export interface QBPassingMetrics {
  player_name: string
  team: string
  dropbacks: number
  completions: number
  comp_pct: number | null
  epa_per_dropback: number | null
  pass_yards: number
  pass_tds: number
  interceptions: number
  sacks_taken: number
  sack_rate: number | null
  scramble_rate: number | null
  avg_air_yards: number | null
  deep_rate: number | null
  screen_rate: number | null
  avg_yac: number | null
  third_down_conv_rate: number | null
  rz_epa: number | null
  rz_dropbacks: number
  play_action_rate?: number | null
  pass_direction: {
    left: DirectionEntry
    middle: DirectionEntry
    right: DirectionEntry
  }
}

export interface RushingMetrics {
  player_name: string
  team: string
  carries: number
  rush_yards: number
  yards_per_carry: number | null
  epa_per_carry: number | null
  success_rate: number | null
  rush_tds: number
  explosive_rate: number | null
  negative_rate: number | null
  rz_carries: number
  rz_epa: number | null
  inside_rate: number | null
  outside_rate: number | null
  by_direction: {
    left: DirectionEntry
    middle: DirectionEntry
    right: DirectionEntry
  }
}

export interface ReceivingMetrics {
  player_name: string
  team: string
  targets: number
  receptions: number
  catch_rate: number | null
  rec_yards: number
  yards_per_target: number | null
  yards_per_reception: number | null
  epa_per_target: number | null
  avg_air_yards: number | null
  avg_yac: number | null
  rec_tds: number
  deep_target_rate: number | null
  short_target_rate: number | null
  rz_targets: number
  rz_tds: number
  by_direction: {
    left: DirectionEntry
    middle: DirectionEntry
    right: DirectionEntry
  }
}

export interface DefensiveMetrics {
  team: string
  sacks: number
  qb_hits: number
  pressures: number
  solo_tackles: number
  assist_tackles: number
  total_tackles: number
  interceptions: number
  passes_defended: number
  forced_fumbles: number
  fumble_recoveries: number
  tackles_for_loss: number
}

export interface PlayerBreakdownEntry {
  season: number
  team: string
  position: string
  player_name: string
  computed_at: string | null
  passing?: QBPassingMetrics
  rushing?: RushingMetrics
  receiving?: ReceivingMetrics
  defense?: DefensiveMetrics
}

export interface PlayerBreakdownResponse {
  status: string
  player_id: string
  season: number
  data: PlayerBreakdownEntry[]
  message?: string
  pct_complete?: number
  current_season?: number
}

// ─── Depth Charts & Snap Counts ───────────────────────────────────────────────

export interface DepthChartEntry {
  player_id: string
  full_name: string | null
  position: string
  depth_chart_position: string | null
  depth_team: number
  team: string
  season: number
  week: number
  game_type: string | null
}

export interface SnapCountEntry {
  player_id: string
  player_name: string | null
  position: string | null
  team: string
  season: number
  week: number
  offense_snaps: number
  offense_pct: number
  defense_snaps: number
  defense_pct: number
  st_snaps: number
  st_pct: number
}

export interface DepthChartResponse {
  status: string
  team: string
  season: number
  data: DepthChartEntry[]
  message?: string
}

export interface SnapCountsResponse {
  status: string
  team: string
  season: number
  data: SnapCountEntry[]
  message?: string
}

// ─── Play-by-Play ─────────────────────────────────────────────────────────────

export interface PBPPlay {
  play_id?: number | null
  game_id?: string | null
  qtr?: number | null
  time?: string | null
  posteam?: string | null
  defteam?: string | null
  down?: number | null
  ydstogo?: number | null
  desc?: string | null
  yards_gained?: number | null
  epa?: number | null
  play_type?: string | null
  [key: string]: unknown
}

export interface PBPResponse {
  status: string
  game_id: string
  total_plays: number
  data: PBPPlay[]
  message?: string
}

// ─── Team Ratings (offense / defense grades) ─────────────────────────────────

export interface TeamRating {
  team: string
  /** Games actually graded — 0 means the grade is the preseason prior only. */
  games: number
  /** 0-100, 50 = league average. Higher = better offense. */
  offense_grade: number
  /** 0-100, 50 = league average. Higher = stingier defense (fewer points allowed). */
  defense_grade: number
  /** Opponent-adjusted points vs league average. */
  offense_rating: number
  defense_rating: number
}

export interface TeamRatingsResponse {
  status: string
  season: number
  through_week: number | null
  total_teams: number
  data: TeamRating[]
  message?: string
}

export interface TeamRatingResponse {
  status: string
  season: number
  data: TeamRating | null
  message?: string
}

// ─── Player Grades (opportunity-weighted, position-relative) ─────────────────

export interface PlayerGradeEntry {
  player_id: string
  player_name: string
  position: string
  games: number
  /** 0-100, 50 = average *for that position*. */
  grade: number
  /** Volume / role component — the stable, predictive part. */
  opportunity_grade: number
  /** Per-play component — noisier. */
  efficiency_grade: number
  /** Fantasy points per game. */
  fppg: number
}

export interface PlayerGradesListResponse {
  status: string
  season: number
  through_week: number | null
  total: number
  data: PlayerGradeEntry[]
  message?: string
}

export interface PlayerGradeDetailResponse {
  status: string
  season: number
  data: PlayerGradeEntry | null
  message?: string
}

// ─── Projections (pre-computed fantasy projections) ──────────────────────────

/**
 * Season-long projected totals for one player: fantasy points and every
 * component stat summed across the projected weeks.
 *
 * Note: the multi-output model emits every stat for every player, so a RB will
 * carry a tiny non-zero `passing_yards`. Only show the stats that matter for a
 * player's position — see POSITION_STATS in SeasonProjectionsTable.
 */
export interface SeasonProjectionEntry {
  player_id: string
  player_name: string
  position: string
  team: string | null
  /** Weeks projected (not games actually played). */
  games: number
  total_points: number | null
  /** Projected points per projected week. */
  ppg: number | null
  /** Summed 10th-percentile projection. */
  floor_total: number | null
  /** Summed 90th-percentile projection. */
  ceiling_total: number | null
  passing_yards: number | null
  passing_tds: number | null
  interceptions: number | null
  rushing_yards: number | null
  rushing_tds: number | null
  receiving_yards: number | null
  receptions: number | null
  receiving_tds: number | null
}

export interface SeasonProjectionsResponse {
  status: string
  season: number
  total?: number
  data: SeasonProjectionEntry[]
  message?: string
}

/** One week of a player's projection, as stored by the projections job. */
export interface WeeklyProjection {
  season: number
  week: number
  player_id: string
  player_name: string
  position: string
  team: string | null
  projected_points: number | null
  floor: number | null
  median: number | null
  ceiling: number | null
  passing_yards: number | null
  passing_tds: number | null
  passing_interceptions: number | null
  rushing_yards: number | null
  rushing_tds: number | null
  receiving_yards: number | null
  receptions: number | null
  receiving_tds: number | null
  /** veteran_ml / rookie_ml / injured_out */
  prediction_type: string | null
  model_version: string | null
  computed_at: string | null
}

export interface PlayerProjectionsResponse {
  status: string
  player_id: string
  data: WeeklyProjection[]
}

/** One week of the board, every player. */
export interface WeeklyProjectionsResponse {
  status: string
  season: number
  week: number | null
  /** Which vintage this is: how many weeks were complete when it was
   *  computed, or null for the current projection. See the projections job. */
  as_of_week: number | null
  count?: number
  data: WeeklyProjection[]
  message?: string
}

// ─── Chat ─────────────────────────────────────────────────────────────────────

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
}

export interface ChatResponse {
  response: string
  history: ChatMessage[]
}

// ─── Health ───────────────────────────────────────────────────────────────────

export interface HealthResponse {
  status: string
  timestamp: string
  systems: {
    player_grading: boolean
    coaching_analytics: boolean
  }
}

// ─── Projection refresh ───────────────────────────────────────────────────────

/** Whether the projections job can be started right now. The endpoint is open,
 *  so a cooldown stands in for auth: one run at a time, then a quiet period. */
export interface ProjectionRefreshState {
  status: string
  can_refresh: boolean
  reason: string | null
  running: boolean
  /** Job created but nothing has started it — the cluster has no room yet. */
  queued: boolean
  job_status: string | null
  last_run_at: string | null
  retry_after_seconds: number
  cooldown_minutes: number
}

export interface ProjectionRefreshStarted {
  status: string
  job_name: string
  message: string
}

/** Progress of the projections pre-computation job. */
export interface ProjectionJobStatus {
  status: string
  job_id?: number
  started_at: string | null
  updated_at: string | null
  total_entries: number
  processed_entries: number
  failed_entries: number
  pct_complete: number
  current_season: number | null
  error_message: string | null
  message?: string
}

// ─── Lineup optimizer ─────────────────────────────────────────────────────────

export interface LineupPlayer {
  player_name: string
  roster_position: string
  team: string | null
  salary: number | null
  projected: number | null
  /** False when the number came from FanDuel's FPPG — defenses, which the model
   *  does not project, and anyone the name join missed. */
  from_model: boolean
}

export interface Lineup {
  lineup: number
  salary: number
  projected: number
  players: LineupPlayer[]
}

/** A slate CSV on file. Uploaded once; every later build reuses it. */
export interface SavedSlate {
  slate_id: number
  season: number
  week: number
  contest: string
  slate_key: string
  filename: string
  players: number
  teams: string[]
  uploaded_at: string | null
  used_at: string | null
  content_hash: string
}

export interface SlateList {
  status: string
  season: number
  week: number | null
  count: number
  data: SavedSlate[]
  note: string
}

export interface LineupResponse {
  status: string
  season: number
  week: number
  objective: string
  /** "upload" when a file was sent, "stored" when the saved slate was used. */
  slate_source: string
  slate_saved: boolean
  saved_slate?: SavedSlate
  /** The row these lineups were recorded to, scored once the week is played. */
  build_id: number | null
  tracked: boolean
  salary_cap: number
  requested: number
  /** Set when fewer lineups were built than asked for — usually the exposure cap. */
  note: string | null
  slate: string
  slate_description: string
  /** Games the chosen slate covers, from our schedule (the CSV has no times). */
  games: { game: string; day: string; kickoff_et: string }[]
  slate_players: number
  /** Rows in the uploaded file before the slate filter. */
  players_in_file: number
  matched_to_projections: number
  count: number
  /** Who these lineups lean on, bounded by exposure_cap within this build. */
  exposure: PlayerExposure[]
  exposure_cap: number
  /** The pool rules actually in force, echoed back. A lock that silently did
   *  nothing is the failure worth designing against. */
  player_rules: Record<string, { min: number | null; max: number | null }>
  /** True when the percentages counted the whole week, not just this build. */
  pool_exposure: boolean
  /** Lineups already recorded for the week that this build stepped around. */
  deduped_against: number
  /** Solved lineups dropped because they were already entered. */
  duplicates_skipped: number
  pool_warnings: string[]
  dedupe_note: string | null
  data: Lineup[]
}

/** One player's share of the lineups counted. */
export interface PlayerExposure {
  player_name: string
  position: string | null
  team: string | null
  salary: number | null
  /** How many lineups he is in. */
  lineups: number
  /** That as a percentage of the lineups counted. */
  exposure: number | null
  /** How many separate builds he appears in — null for a single build. */
  builds: number | null
  /** Which slots he filled, e.g. { MVP: 2, AnyFLEX: 3 } on a Showdown. */
  slots: Record<string, number> | null
  projected: number | null
  /** Fills in once the week is scored. */
  actual: number | null
  from_model: boolean
}

/** Exposure pooled across every recorded build — what the per-build cap cannot see. */
export interface ExposureResponse {
  status: string
  season: number
  week: number | null
  build_id: number | null
  message?: string
  builds: number
  lineups: number
  players_used: number
  /** Every cap in force across the pooled builds. */
  exposure_caps: number[]
  weeks: number[]
  /** Players above the tightest cap once the builds are pooled. */
  over_cap: string[]
  data: PlayerExposure[]
  note: string
}

/** One week of the optimizer's own record. */
export interface LineupWeekPerformance {
  week: number
  builds: number
  lineups: number
  scored_lineups: number
  projected: number | null
  /** The objective `projected` is a total of; "mixed" when builds differ. */
  projected_scale?: string | null
  actual: number | null
  /** Only drawn for mean builds: a sum of ceilings minus a score is not an error. */
  error: number | null
  best_lineup_actual: number | null
  /** What FanDuel's own FPPG would have built from the same pool, scored. */
  fppg_baseline: number | null
  /** The best lineup the slate held, in hindsight. */
  best_possible: number | null
  beat_fppg: number
  compared_to_fppg: number
  beat_fppg_rate: number | null
  worst_lineup_actual: number | null
}

/** The same lineups cut by objective instead of by week. */
export interface LineupObjectivePerformance extends LineupWeekPerformance {
  objective: string
  /** Showdown lineups are five players and classic nine, so they are kept apart. */
  contest: string
}

/** One lineup as it was built, and how it ended up. */
export interface LineupRecordPlayer {
  slot: string
  player_name: string
  team: string | null
  salary: number | null
  projected: number | null
  actual: number | null
  from_model: boolean
}

export interface LineupRecord {
  lineup: number
  salary: number | null
  projected: number | null
  actual: number | null
  unscored_players: number | null
  players: LineupRecordPlayer[]
}

export interface LineupBuildRecord {
  build_id: number
  built_at: string | null
  objective: string
  contest: string
  slate: string
  salary_cap: number | null
  exclude_players: string | null
  /** The correlation rules this build ran under; null on older builds. */
  max_per_team: number | null
  stack_qb: number | null
  rb_with_qb: boolean | null
  /** Points charged per percent of projected ownership; null on older builds. */
  ownership_weight: number | null
  /** When the board it read was computed — a stale one is otherwise invisible. */
  projection_computed_at: string | null
  fppg_baseline: number | null
  fppg_projected: number | null
  best_possible: number | null
  scored_at: string | null
  lineups: LineupRecord[]
}

export interface LineupPerformance {
  status: string
  season: number
  week: number | null
  message?: string
  weeks: LineupWeekPerformance[]
  totals: {
    builds: number
    lineups: number
    scored_lineups: number
    weeks_scored: number
    projected: number | null
    actual: number | null
    fppg_baseline: number | null
    best_possible: number | null
    beat_fppg: number
    compared_to_fppg: number
    beat_fppg_rate: number | null
  }
  by_objective: LineupObjectivePerformance[]
  /** Whether the record can yet say one objective beat another, and which. */
  objective_verdict: {
    comparable: boolean
    /** The contest the verdict was drawn inside. */
    contest: string | null
    objectives_scored: number
    scored_lineups: number
    weeks_scored: number
    best: string | null
    worst: string | null
    spread: number | null
    one_week_only: boolean
    /** "pooled": the ranking also measures how deep each objective was built. */
    basis?: string
  }
  /** Objectives compared only inside one week at one requested depth. */
  matched_depth?: {
    cells: { week: number; contest: string; requested: number; top_k: number
             actual: Record<string, number> }[]
    pairs: { contest: string; first: string; second: string; cells: number
             gaps: number[]; mean_gap: number; first_ahead: number }[]
    note: string
  }
  /** A build's top five against its lineups ranked eleventh and below, per week. */
  depth?: {
    weeks: { week: number; builds: number; top_5: number; rank_11_plus: number
             gap: number }[]
    weeks_counted: number
    mean_gap: number | null
    weeks_top_ahead: number
    note: string
  }
  /** Present only when a single week was asked for. */
  builds?: LineupBuildRecord[]
  note: string
}

export interface SlateCoverage {
  status: string
  season: number
  week: number | null
  projected_players?: number
  by_position?: Record<string, number>
  computed_at?: string | null
  note?: string
  message?: string
}

/* ── Trench report: line-of-scrimmage ratings ─────────────────────────────── */

export interface LineUnitRating {
  team: string
  run_block: number | null
  run_stop: number | null
  pass_block: number | null
  pass_rush: number | null
  /** "in-season", "prior-regressed", or "blend w=0.xx" — what the grade rests on. */
  basis?: string
  games?: number
}

export interface LineUnitsResponse {
  season: number
  through_week: number | null
  scale: string
  units: LineUnitRating[]
}

export interface LineMatchup {
  season: number
  week: number
  team: string
  opponent: string
  home: boolean
  /** 0–100, 50 = even matchup. 80+ is a large edge, not merely a good offense. */
  run_matchup: number | null
  pass_matchup: number | null
  run_block: number | null
  run_stop: number | null
  pass_block: number | null
  pass_rush: number | null
}

export interface LineMatchupsResponse {
  season: number
  week: number
  basis: string
  bands: { from: number; to: number; label: string }[]
  matchups: LineMatchup[]
}

export interface LineBand {
  band: string
  team_games: number
  mean_rating: number
  ypc: number
  /** Yards per carry minus that team's own season average — team quality removed. */
  ypc_vs_own: number
  rush_yards: number
  stuff_rate: number
}

export interface LineBacktestResponse {
  seasons: number[]
  first_week: number
  team_games: number
  matchup_bands: LineBand[]
  /** The opponent's front graded alone — the half that is new information. */
  opponent_bands: LineBand[]
  correlations: {
    ypc_vs_own: number | null
    game_ypc: number | null
    rush_yards: number | null
    game_aly: number | null
    own_vs_opp?: Record<string, { game_ypc: number; ypc_vs_own: number }>
    per_season_ypc_vs_own: Record<string, number>
  }
}

// ---------------------------------------------------------------- coverage

/**
 * One cornerback's coverage grade. 0–100, 50 = league average, high = GOOD
 * coverage, so the corners to attack are the low ones.
 *
 * `yards_per_target` is present for reference and should not be ranked on: it
 * does not persist (a corner against himself, career odd/even weeks, r =
 * 0.188), while completion rate allowed does (0.519). A corner sees a median
 * of 26 targets a season and yards per completion rides on a few long plays.
 */
export interface CoverageCorner {
  pfr_player_id: string
  player_name: string | null
  team: string | null
  position: string | null
  /** THIS season's charted targets — the sample behind the raw rate. */
  targets: number
  games: number
  /** Targets including last season's carry-over, which drives the shrinkage. */
  targets_weighted: number
  targets_per_game: number | null
  /** How deep he is tested. A role trait (r = 0.733), not a quality measure. */
  adot: number | null
  cmp_pct_allowed: number | null
  shrunk_cmp_allowed: number | null
  /** Reference only. Not a trait — see the interface note. */
  yards_per_target: number | null
  cover_grade: number
  band: string
}

export interface CoverageCornersResponse {
  season: number
  through_week: number | null
  scale: string
  shrinkage_targets: number
  not_a_trait: string
  bands: { from: number; to: number; label: string }[]
  corners: CoverageCorner[]
}

export interface CoverageSecondary {
  team: string
  corners: number
  cover_rate: number | null
  /**
   * Completion-rate gap between the best and worst regular corner. Read it
   * next to the grade: a secondary can average out fine and still have one
   * side worth attacking, and the average cannot see that.
   */
  cover_spread: number | null
  adot: number | null
  weakest_corner: string | null
  weakest_grade: number | null
  cover_grade: number
  band: string
}

export interface CoverageSecondariesResponse {
  season: number
  through_week: number | null
  scale: string
  bands: { from: number; to: number; label: string }[]
  secondaries: CoverageSecondary[]
}

/**
 * A receiver and the secondary he faces. `coverage_lean` is advisory text, not
 * a multiplier — `projected_points` is the board's own number and is never
 * adjusted by a coverage grade. For WR the lean is always `context only`,
 * because the WR coverage matchup has failed three independent tests.
 */
export interface CoverageReceiver {
  player_id: string
  player_name: string | null
  position: string
  projected_points: number | null
  ceiling: number | null
  coverage_lean: string
}

export interface CoverageMatchup {
  season: number
  week: number
  team: string
  opponent: string
  home: boolean
  opp_cover_grade: number
  opp_cover_band: string
  opp_cover_spread: number | null
  opp_weakest_corner: string | null
  opp_weakest_grade: number | null
  receivers: CoverageReceiver[]
  opp_corners?: Partial<CoverageCorner>[]
}

export interface CoverageMatchupsResponse {
  season: number
  week: number
  bands: { from: number; to: number; label: string }[]
  lean_is_advisory: boolean
  matchups: CoverageMatchup[]
}

// ---------------------------------------------------------------------------
// The player pool: lock, exclude, exposure
//
// One dial. 0% is an exclusion, 100% is a lock, and the cases in between are a
// share of the lineups — a floor as well as a ceiling, because the point of
// typing 40 is to get 40. The global exposure cap can do none of this: it
// applies to everyone equally, and can neither require a player nor name one.

export type PoolRuleKind =
  | 'lock' | 'exclude' | 'out' | 'target' | 'band' | 'floor' | 'cap'

export interface PoolRule {
  min_exposure: number | null
  max_exposure: number | null
  kind: PoolRuleKind
  note: string | null
  updated_at: string | null
}

/** What a player has actually scored this season.
 *
 *  Description, not a band: measured on 2026 weeks 5–9 (n=617) a low-to-high
 *  band covers 71.0% of a player's next result against the model band's 81.7%,
 *  and both ends drift outward all season as the sample grows rather than as
 *  the player changes. Shown because it reads well, never used to rank. */
export interface PlayerHistory {
  games: number
  low: number
  high: number
  median: number
}

export interface PoolPlayer {
  nickname: string
  position: string
  roster_position: string | null
  team: string | null
  opponent: string | null
  game: string | null
  salary: number | null
  fppg: number | null
  injury_flag: string | null
  projected_points: number | null
  /** False for defenses: the model projects skill positions only, so that slot
   *  runs on FanDuel's own FPPG from the uploaded file. */
  from_model: boolean
  rosterable: boolean
  floor: number | null
  ceiling: number | null
  median: number | null
  ownership: number | null
  value: number | null
  /** How many of the week's already-entered lineups hold him, pooled across
   *  every recorded build — usually what the rule being set is reacting to. */
  entered_lineups: number
  entered_exposure: number | null
  history: PlayerHistory | null
  rule: PoolRule | null
  /** Expert articles' calls this week (Players to Target). Display only. */
  expert: { tags: string[]; articles: string[] } | null
  /** Set when a teammate (or he) was ruled out after the board was built:
   *  "ruled out", or "promoted x1.78 with X ruled out". */
  scratch: string | null
}

export interface PlayerPoolResponse {
  status: string
  season: number
  week: number
  slate: SavedSlate
  count: number
  players_in_file: number
  lineups_entered: number
  rules_set: number
  positions: string[]
  note: string
  data: PoolPlayer[]
}

/** One player's rule as the write endpoint takes it. `rule` is the shorthand
 *  ("lock" / "exclude" / "40"); the two numbers are the long form, and both
 *  null clears. */
export interface PoolRuleWrite {
  nickname: string
  rule?: string
  min_exposure?: number | null
  max_exposure?: number | null
  note?: string | null
}

export interface PoolRulesResponse {
  status: string
  season: number
  week: number
  slate_id: number
  set: number
  cleared: string[]
  rules: Record<string, PoolRule>
  note: string
}

// ---------------------------------------------------------------------------
// Consistency
//
// Ranked on VOLUME steadiness, never on scoring spread. Split-half on 2025
// (n=210), a player's fantasy-point SD correlates +0.111 with his own other
// half and -0.047 once scoring level is controlled — the same players' mean
// self-correlates +0.643, so the signal is not missing, the property is.
// Opportunities per game self-correlate +0.943 and their dispersion +0.412
// with the volume level controlled, which is the half that measures.

export interface ConsistencyPlayer {
  player: string
  position: string
  team: string | null
  games: number
  salary: number | null
  opportunities_per_game: number
  opportunity_low: number
  opportunity_high: number
  opportunity_cv: number | null
  /** 100 × (1 − the CV of opportunities per game). High means steady. */
  volume_steadiness: number
  steadiness_rank: number | null
  position_rank: number | null
  opportunities_recent: number
  opportunity_trend: number | null
  /** Everything below is description. None of it enters the ranking. */
  points_per_game: number
  points_low: number
  points_high: number
  points_median: number
  points_sd: number
  points_cv: number | null
  points_recent: number
  hit_rate_10: number
  hit_rate_15: number
  summary: string
}

export interface ConsistencyResponse {
  status: string
  season: number
  through_week: number | null
  count: number
  players_considered: number
  ranked_by: string
  why_not_scoring: string
  what_does_measure: string
  small_sample_warning: string
  best_single_predictor: string
  min_opportunities: number
  data: ConsistencyPlayer[]
}

/** One expert pick set beside our board (GET /targets/). Display only. */
export interface TargetRow {
  player_id: string | null
  player: string
  position: 'QB' | 'RB' | 'WR' | 'TE'
  team: string | null
  tags: string[]
  articles: string[]
  pile: 'agree' | 'skeptical' | 'no_board'
  why: string
  projected: number | null
  floor: number | null
  ceiling: number | null
  proj_rank: number | null
  salary: number | null
  value: number | null
  value_rank: number | null
  actual: number | null
  vs_board: number | null
}

export interface TargetPileScore {
  n: number
  mean_actual: number
  mean_projected: number
  mean_vs_board: number
  beat_board: number
}

export interface TargetsResponse {
  season: number
  week: number
  count: number
  agree: TargetRow[]
  skeptical: TargetRow[]
  no_board: TargetRow[]
  scored: { agree?: TargetPileScore; skeptical?: TargetPileScore } | null
  depth: Record<string, number>
  articles: string[]
  rule?: string
  notes: TargetNotes | null
  lineups?: TargetLineup[]
}

export interface TargetLineupPlayer {
  slot: string
  player: string
  player_id: string | null
  position: string | null
  team: string | null
  salary: number | null
  projected: number | null
  ceiling: number | null
  actual: number | null
}

/** A cash or tournament lineup built from the article pool, our board choosing. */
export interface TargetLineup {
  kind: 'cash' | 'gpp'
  title: string
  rationale: string
  players: TargetLineupPlayer[]
  salary: number
  projected: number
  ceiling: number
  actual: number | null
  unscored: number | null
  updated_at: string
}

/** The week's notes: our own summary of the articles. `## ` heads, `- ` bullets. */
export interface TargetNotes {
  body: string
  updated_at: string
}

export interface PicksUploadResponse {
  stored: number
  articles: string[]
  unmatched: string[]
  note: string | null
}

/** GET /optimizer/injury-check: ESPN's in-week news against the board. */
export type InjuryChangeKind = 'out' | 'cleared' | 'questionable'

export interface InjuryPromotion {
  nickname: string
  from: number
  to: number
  salary: number | null
}

export interface InjuryChange {
  nickname: string
  team: string
  position: string
  salary: number | null
  kind: InjuryChangeKind
  espn_status: string
  board_points: number | null
  injury: string | null
  comment: string | null
  updated: string | null
  applied: boolean
  started: boolean
  promotes: InjuryPromotion[]
}

export interface InjuryCheckResponse {
  status: string
  season: number
  week: number
  checked_at: string | null
  board_computed_at: string | null
  window: { since: string; until: string }
  feed_rows: number
  fresh_rows: number
  pending: number
  changes: InjuryChange[]
}
