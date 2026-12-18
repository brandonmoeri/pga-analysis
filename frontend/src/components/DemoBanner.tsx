interface Props {
  /** What on this page is placeholder output. */
  children: React.ReactNode
}

/**
 * Shown on pages whose numbers come from the backend's placeholder models.
 * Remove from a page once that page is wired to real predictions.
 */
export default function DemoBanner({ children }: Props) {
  return (
    <div
      role="note"
      className="flex items-start gap-3 rounded-xl border border-gold/50 bg-gold/10 px-4 py-3 text-sm text-pine"
    >
      <span className="mt-0.5 shrink-0 rounded-full bg-gold-dark px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-cream">
        Demo data
      </span>
      <p className="text-pine/80">
        {children} The trained models aren't connected yet, so these aren't real predictions.
      </p>
    </div>
  )
}
