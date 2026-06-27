import { ArrowLeft, Droplets, Clock, Timer, Waves, AlertTriangle, MapPin } from 'lucide-react'
import type { PredictOutput } from '@/lib/api'

interface Props {
  result: PredictOutput
  onBack: () => void
  backLabel?: string
}

export default function ResultPage({ result, onBack, backLabel = 'Retour' }: Props) {
  const urgent = result.hours_until_irrigation <= 0.5

  const outputs = [
    {
      icon: Droplets,
      label: "Quantité d'eau optimale",
      value: `${result.water_quantity_optimal_l.toFixed(1)} L`,
      color: '#01623a',
      bg: '#ecfdf5',
    },
    {
      icon: Clock,
      label: 'Irrigation recommandée',
      value: urgent ? 'MAINTENANT' : `dans ${result.hours_until_irrigation.toFixed(1)} h`,
      color: urgent ? '#dc2626' : '#16a34a',
      bg: urgent ? '#fef2f2' : '#f0fdf4',
    },
    {
      icon: Timer,
      label: "Durée d'irrigation",
      value: `${result.irrigation_duration_min.toFixed(1)} min`,
      color: '#ea580c',
      bg: '#fff7ed',
    },
    {
      icon: Waves,
      label: 'Consommation prévue',
      value: `${result.future_water_consumption_l.toFixed(1)} L`,
      color: '#7c3aed',
      bg: '#f5f3ff',
    },
  ]

  return (
    <div className="min-h-full bg-[#f0f2f5] flex flex-col -mt-8">
      {/* Dark header */}
      <div className="bg-[#01623a] px-5 pb-8 pt-4">
        <button
          onClick={onBack}
          className="flex items-center gap-1.5 text-white/60 text-sm mb-6 hover:text-white transition-colors"
        >
          <ArrowLeft className="w-4 h-4" />
          {backLabel}
        </button>

        <p className="text-white/80 text-xs uppercase tracking-widest mb-1">Résultat de la prédiction</p>
        <p className="text-white text-4xl font-bold">
          {result.water_quantity_optimal_l.toFixed(1)}
          <span className="text-2xl font-normal text-white/70 ml-1">L</span>
        </p>
        <p className="text-white/70 text-xs mt-1">
          {new Date(result.timestamp).toLocaleString('fr-FR')}
        </p>

        {urgent && (
          <div className="mt-4 flex items-center gap-2 bg-red-500 border border-red-500/30 rounded-xl px-3 py-2">
            <AlertTriangle className="w-4 h-4 text-white shrink-0" />
            <p className="text-white text-xs font-medium">Irrigation urgente recommandée</p>
          </div>
        )}
      </div>

      {/* Results cards */}
      <div className="flex-1 px-4 -mt-3">
        <div className="bg-white rounded-2xl shadow-sm p-4 mb-4 space-y-3">
          {outputs.map(({ icon: Icon, label, value, color, bg }) => (
            <div
              key={label}
              className="flex items-center justify-between p-3 rounded-xl"
              style={{ backgroundColor: bg }}
            >
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 rounded-full flex items-center justify-center" style={{ backgroundColor: `${color}20` }}>
                  <Icon className="w-4 h-4" style={{ color }} />
                </div>
                <p className="text-xs text-slate-500 font-medium">{label}</p>
              </div>
              <p className="text-sm font-bold" style={{ color }}>{value}</p>
            </div>
          ))}
        </div>

        {/* Inputs summary */}
        <div className="bg-white rounded-2xl shadow-sm p-4 mb-4">
          <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3">Paramètres utilisés</p>
          <div className="grid grid-cols-3 gap-2">
            {[
              { l: 'Température', v: `${result.inputs.temperature}°C` },
              { l: 'Humidité', v: `${result.inputs.humidity}%` },
              { l: 'Niveau eau', v: `${result.inputs.water_level}%` },
              { l: 'Pompe', v: result.inputs.pump_on ? 'ON' : 'OFF' },
              { l: 'Sol', v: `${result.inputs.soil_moisture_approx}%` },
              { l: 'pH sol', v: `${result.inputs.soil_ph_approx}` },
            ].map(({ l, v }) => (
              <div key={l} className="bg-slate-50 rounded-xl p-2.5 text-center">
                <p className="text-[10px] text-slate-400 mb-0.5">{l}</p>
                <p className="text-xs font-bold text-slate-700">{v}</p>
              </div>
            ))}
          </div>
          <div className="flex items-center gap-1.5 mt-2 pt-2 border-t border-slate-50">
            <MapPin className="w-3 h-3 text-slate-400" />
            <p className="text-[10px] text-slate-400">{result.inputs.lat}, {result.inputs.lon} — météo via API</p>
          </div>
        </div>
      </div>
    </div>
  )
}
