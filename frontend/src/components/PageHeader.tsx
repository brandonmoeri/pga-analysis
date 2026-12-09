interface Props {
  eyebrow: string
  title: string
  subtitle?: string
}

export default function PageHeader({ eyebrow, title, subtitle }: Props) {
  return (
    <header className="space-y-2 pb-2">
      <p className="eyebrow">{eyebrow}</p>
      <h1 className="text-4xl md:text-5xl font-semibold tracking-tight">{title}</h1>
      {subtitle && <p className="text-pine/60 max-w-2xl">{subtitle}</p>}
    </header>
  )
}
