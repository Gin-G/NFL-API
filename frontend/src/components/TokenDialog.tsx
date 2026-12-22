import { useEffect, useRef, useState, type FormEvent } from 'react'
import { setTokenAsker } from '../api/client'

/** Asks for the API's admin token when a write is refused (api/client.ts). */
export default function TokenDialog() {
  const [open, setOpen] = useState(false)
  const [rejected, setRejected] = useState(false)
  const [value, setValue] = useState('')
  const answer = useRef<((token: string | null) => void) | null>(null)

  useEffect(() => {
    setTokenAsker((wasRejected) => {
      setRejected(wasRejected)
      setValue('')
      setOpen(true)
      return new Promise((resolve) => {
        answer.current = resolve
      })
    })
    return () => {
      setTokenAsker(null)
      answer.current?.(null)
    }
  }, [])

  const close = (token: string | null) => {
    setOpen(false)
    answer.current?.(token)
    answer.current = null
  }

  if (!open) return null

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (value.trim()) close(value.trim())
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onKeyDown={(e) => e.key === 'Escape' && close(null)}
    >
      <form
        onSubmit={submit}
        role="dialog"
        aria-modal="true"
        aria-labelledby="token-title"
        className="w-full max-w-sm rounded-lg border border-slate-700 bg-slate-800 p-5"
      >
        <h2 id="token-title" className="text-lg font-semibold text-slate-100">
          Access token needed
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          {rejected
            ? 'That token was not accepted. Enter the current one.'
            : 'Making changes needs the API access token. This browser will remember it.'}
        </p>
        <input
          type="password"
          autoFocus
          autoComplete="off"
          aria-label="Access token"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          className="mt-4 w-full rounded border border-slate-600 bg-slate-900 px-3 py-2 text-slate-100"
        />
        <div className="mt-4 flex justify-end gap-2">
          <button type="button" onClick={() => close(null)} className="rounded px-3 py-2 text-sm text-slate-300">
            Cancel
          </button>
          <button
            type="submit"
            disabled={!value.trim()}
            className="rounded bg-brand-green px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            Continue
          </button>
        </div>
      </form>
    </div>
  )
}
