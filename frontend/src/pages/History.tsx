import { useEffect, useState } from 'react'
import { Droplets, AlertCircle, TrendingUp, Clock } from 'lucide-react'
import { Skeleton } from '@/components/ui/skeleton'
import { getHistory, type PredictOutput } from '@/lib/api'
import ResultPage from '@/components/ResultPage'

function StatusDot({ hours }: { hours: number }) {
  if (hours <= 0.5) return <span className="w-2 h-2 rounded-full bg-red-500 shrink-0" />
  if (hours <= 4) return <span className="w-2 h-2 rounded-full bg-orange-400 shrink-0" />
  return <span className="w-2 h-2 rounded-full bg-emerald-400 shrink-0" />
}

export default function History() {
  const [history, setHistory] = useState<PredictOutput[]>([])
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState<PredictOutput | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    getHistory()
      .then(setHistory)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  if (selected) {
    return (
      <ResultPage
        result={selected}
        onBack={() => setSelected(null)}
        backLabel="Historique"
      />
    )
  }

  const reversed = [...history].reverse()

  return (
    <div className="min-h-full bg-[#f0f2f5] flex flex-col -mt-8">
      <div className="px-5 pb-3 ">
        <p className="text-slate-400 text-sm">
          {loading ? '…' : `${history.length} prédiction${history.length !== 1 ? 's' : ''} enregistrée${history.length !== 1 ? 's' : ''}`}
        </p>
      </div>

      {/* Legend */}
      {!loading && history.length > 0 && (
        <div className="flex items-center gap-4 px-5">
          {[
            { color: 'bg-red-500', l: 'Urgent (< 30min)' },
            { color: 'bg-orange-400', l: 'Bientôt (< 4h)' },
            { color: 'bg-emerald-400', l: 'OK' },
          ].map(({ color, l }) => (
            <div key={l} className="flex items-center gap-1.5">
              <span className={`w-2 h-2 rounded-full ${color}`} />
              <span className="text-[10px] text-slate-400">{l}</span>
            </div>
          ))}
        </div>
      )}

      <div className="flex-1 px-4 pt-3">
        {error && (
          <div className="flex items-center gap-2 bg-red-50 border border-red-100 rounded-2xl p-4 mb-3">
            <AlertCircle className="w-4 h-4 text-red-500 shrink-0" />
            <p className="text-sm text-red-600">{error}</p>
          </div>
        )}


        {loading ? (
          <div className="bg-white rounded-2xl shadow-sm overflow-hidden">
            {[...Array(5)].map((_, i) => (
              <div key={i} className={`px-4 py-3 ${i < 4 ? 'border-b border-slate-50' : ''}`}>
                <Skeleton className="h-4 w-32 mb-2" />
                <Skeleton className="h-3 w-48" />
              </div>
            ))}
          </div>
        ) : history.length === 0 ? (
          <div className="bg-white rounded-2xl shadow-sm p-10 flex flex-col items-center gap-3 text-center">
            <div className="w-14 h-14 bg-slate-50 rounded-full flex items-center justify-center">
              <Droplets className="w-7 h-7 text-slate-300" />
            </div>
            <p className="font-semibold text-slate-600">Aucune prédiction</p>
            <p className="text-sm text-slate-400">Faites votre première prédiction depuis l'onglet Prédiction</p>
          </div>
        ) : (
          <div className="bg-white rounded-2xl shadow-sm overflow-hidden">
            {reversed.map((item, idx) => (
              <button
                key={item.id}
                onClick={() => setSelected(item)}
                className={`w-full flex items-center gap-3 px-4 py-3.5 text-left hover:bg-slate-50 active:bg-slate-100 transition-colors ${idx < reversed.length - 1 ? 'border-b border-slate-50' : ''
                  }`}
              >
                {/* Icon */}
                <div className="w-10 h-10 bg-[#1B4F72]/10 rounded-xl flex items-center justify-center shrink-0">
                  <Droplets className="w-4 h-4 text-[#1B4F72]" />
                </div>

                {/* Info */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 mb-0.5">
                    <StatusDot hours={item.hours_until_irrigation} />
                    <p className="text-sm font-semibold text-slate-800 truncate">
                      {item.water_quantity_optimal_l.toFixed(1)} L
                    </p>
                    <span className="text-[10px] text-slate-400">
                      {item.inputs.pump_on ? '· Pompe ON' : '· Pompe OFF'}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 truncate">
                    {new Date(item.timestamp).toLocaleString('fr-FR', {
                      day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit'
                    })}
                    {' · '}T {item.inputs.temperature}°C · Niv {item.inputs.water_level}%
                  </p>
                </div>

                {/* Right values */}
                <div className="text-right shrink-0">
                  <div className="flex items-center gap-1 justify-end">
                    <TrendingUp className="w-3 h-3 text-emerald-500" />
                    <p className="text-xs font-semibold text-emerald-600">
                      {item.irrigation_duration_min.toFixed(1)} min
                    </p>
                  </div>
                  <div className="flex items-center gap-1 justify-end mt-0.5">
                    <Clock className="w-3 h-3 text-slate-300" />
                    <p className="text-[10px] text-slate-400">
                      {item.hours_until_irrigation <= 0.5
                        ? 'Urgent'
                        : `${item.hours_until_irrigation.toFixed(1)} h`}
                    </p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        )}


      </div>
    </div>
  )
}
