import axios, { type InternalAxiosRequestConfig } from 'axios'

export const apiClient = axios.create({
  baseURL: '',
  timeout: 60000,
})

// Anything that changes data needs the API's admin token (app/auth.py). It is
// asked for the first time a write is refused, then kept in this browser.
const STORAGE_KEY = 'nfl-api-token'
const HEADER = 'X-API-Token'

type Asker = (rejected: boolean) => Promise<string | null>
let ask: Asker | null = null
let asking: Promise<string | null> | null = null

/** The layout's TokenDialog registers itself here. */
export function setTokenAsker(fn: Asker | null) {
  ask = fn
}

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem(STORAGE_KEY)
  if (token && config.method !== 'get') config.headers.set(HEADER, token)
  return config
})

apiClient.interceptors.response.use(undefined, async (error) => {
  const config = error.config as InternalAxiosRequestConfig | undefined
  if (error.response?.status !== 401 || !config || config.method === 'get' || !ask) throw error
  const rejected = Boolean(config.headers.get(HEADER))
  if (rejected) localStorage.removeItem(STORAGE_KEY)
  // Several refused writes share one dialog.
  asking ??= ask(rejected).finally(() => {
    asking = null
  })
  const token = await asking
  if (!token) throw error
  localStorage.setItem(STORAGE_KEY, token)
  return apiClient.request(config)
})
