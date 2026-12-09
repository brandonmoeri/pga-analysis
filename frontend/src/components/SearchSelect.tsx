import { useEffect, useId, useMemo, useRef, useState } from 'react'

export interface SearchOption {
  value: string
  label: string
  hint?: string
}

interface Props {
  label: string
  options: SearchOption[]
  value: string
  onChange: (value: string) => void
  placeholder?: string
  loading?: boolean
  maxResults?: number
  /** Empty the box after each choice, for adding items to a list one at a time. */
  clearOnSelect?: boolean
}

const words = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)

// Every typed word must match a different word of the option. A typed word
// matches when it starts the option word ("augu" -> "augusta"), or when the
// option word is an initial that starts the typed word ("scottie" -> "S."),
// so "Scottie Scheffler" finds "S. Scheffler".
// Returns -1 for no match, else how many words matched only through an
// initial: lower is a closer match.
function matchScore(query: string[], option: string[]): number {
  const used = new Set<number>()
  let viaInitial = 0
  for (const q of query) {
    let i = option.findIndex((w, idx) => !used.has(idx) && w.startsWith(q))
    if (i === -1) {
      i = option.findIndex((w, idx) => !used.has(idx) && w.length === 1 && q.startsWith(w))
      if (i === -1) return -1
      viaInitial++
    }
    used.add(i)
  }
  return viaInitial
}

export default function SearchSelect({
  label,
  options,
  value,
  onChange,
  placeholder,
  loading = false,
  maxResults = 50,
  clearOnSelect = false,
}: Props) {
  const id = useId()
  const listRef = useRef<HTMLUListElement>(null)
  const selected = options.find((o) => o.value === value)
  const [query, setQuery] = useState(selected?.label ?? '')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)

  // Keep the text in step when the selection changes from outside.
  useEffect(() => {
    if (selected) setQuery(selected.label)
  }, [selected])

  const indexed = useMemo(() => options.map((o) => ({ o, w: words(o.label) })), [options])

  const filtered = useMemo(() => {
    const q = words(query)
    if (q.length === 0 || (selected && query === selected.label)) {
      return options.slice(0, maxResults)
    }
    const scored = indexed
      .map(({ o, w }) => ({ o, score: matchScore(q, w) }))
      .filter((m) => m.score >= 0)
    // When something matches directly ("scheff" -> "S. Scheffler"), hide the
    // options that only matched through an initial (every other "S. ...").
    const best = Math.min(...scored.map((m) => m.score))
    return scored
      .filter((m) => m.score === best)
      .map((m) => m.o)
      .slice(0, maxResults)
  }, [query, indexed, options, selected, maxResults])

  useEffect(() => setActive(0), [query])

  useEffect(() => {
    listRef.current?.children[active]?.scrollIntoView({ block: 'nearest' })
  }, [active])

  const choose = (o: SearchOption) => {
    onChange(o.value)
    if (clearOnSelect) {
      setQuery('')
    } else {
      setQuery(o.label)
      setOpen(false)
    }
  }

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setOpen(true)
      setActive((a) => Math.min(a + 1, filtered.length - 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setActive((a) => Math.max(a - 1, 0))
    } else if (e.key === 'Enter') {
      if (open && filtered[active]) {
        e.preventDefault()
        choose(filtered[active])
      }
    } else if (e.key === 'Escape') {
      setOpen(false)
    }
  }

  const showUnmatched = !open && !selected && !clearOnSelect && query.trim() !== ''

  return (
    <div className="relative">
      <label htmlFor={id} className="field-label">
        {label}
      </label>
      <input
        id={id}
        type="text"
        role="combobox"
        aria-expanded={open}
        aria-controls={`${id}-list`}
        aria-autocomplete="list"
        autoComplete="off"
        value={query}
        placeholder={loading ? 'Loading…' : placeholder}
        disabled={loading}
        onChange={(e) => {
          setQuery(e.target.value)
          setOpen(true)
          if (value && !clearOnSelect) onChange('')
        }}
        onFocus={(e) => {
          e.target.select()
          setOpen(true)
        }}
        onBlur={() => setOpen(false)}
        onKeyDown={onKeyDown}
        className={`input ${
          showUnmatched ? 'border-flag/60' : ''
        }`}
      />
      {showUnmatched && (
        <p className="text-xs text-flag mt-1">Choose a {label.toLowerCase()} from the list.</p>
      )}
      {open && !loading && (
        <ul
          id={`${id}-list`}
          ref={listRef}
          role="listbox"
          className="absolute z-20 mt-1 w-full max-h-64 overflow-auto bg-paper border border-sand rounded-lg shadow-xl py-1"
        >
          {filtered.length === 0 ? (
            <li className="px-3 py-2 text-sm text-pine/50">No matches</li>
          ) : (
            filtered.map((o, i) => (
              <li
                key={o.value}
                role="option"
                aria-selected={o.value === value}
                // mousedown, not click, so the choice lands before the input blurs
                onMouseDown={(e) => {
                  e.preventDefault()
                  choose(o)
                }}
                onMouseEnter={() => setActive(i)}
                className={`px-3 py-2 cursor-pointer text-sm flex justify-between gap-2 ${
                  i === active ? 'bg-sand/50' : ''
                } ${o.value === value ? 'font-semibold text-fairway' : ''}`}
              >
                <span>{o.label}</span>
                {o.hint && <span className="text-pine/40 shrink-0">{o.hint}</span>}
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  )
}
