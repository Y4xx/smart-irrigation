import { useState } from 'react'
import { Droplets, Thermometer, Wind, Gauge, MapPin, Loader2, AlertCircle, ChevronRight, LocateFixed } from 'lucide-react'
import { predict, type PredictOutput } from '@/lib/api'
import ResultPage from '@/components/ResultPage'

const DEFAULT = {
  temperature: 20.7,
  humidity: 26.2,
  water_level: 84.2,
  pump_on: 0,
  lat: 48.8566,
  lon: 2.3522,
}

const FIELDS = [
  { key: 'temperature', label: 'Température', unit: '°C', icon: Thermometer, step: '0.1', min: -10, max: 60 },
  { key: 'humidity',    label: 'Humidité air',  unit: '%',  icon: Wind,        step: '0.1', min: 0,   max: 100 },
  { key: 'water_level', label: 'Niveau réservoir', unit: '%', icon: Gauge,    step: '0.1', min: 0,   max: 100 },
  { key: 'lat',         label: 'Latitude',      unit: '°',  icon: MapPin,      step: '0.0001', min: -90, max: 90 },
  { key: 'lon',         label: 'Longitude',     unit: '°',  icon: MapPin,      step: '0.0001', min: -180, max: 180 },
]

export default function Predict() {
  const [form, setForm]       = useState(DEFAULT)
  const [loading, setLoading] = useState(false)
  const [result, setResult]   = useState<PredictOutput | null>(null)
  const [error, setError]     = useState<string | null>(null)
  const [geoLoading, setGeoLoading] = useState(false)
  const [geoError, setGeoError]     = useState<string | null>(null)

  const set = (k: string, v: string) =>
    setForm(f => ({ ...f, [k]: parseFloat(v) || 0 }))

  function getLocation() {
    if (!navigator.geolocation) {
      setGeoError('Géolocalisation non supportée par ce navigateur')
      return
    }
    setGeoLoading(true)
    setGeoError(null)
    navigator.geolocation.getCurrentPosition(
      pos => {
        const round4 = (n: number) => Math.round(n * 10000) / 10000
        setForm(f => ({ ...f, lat: round4(pos.coords.latitude), lon: round4(pos.coords.longitude) }))
        setGeoLoading(false)
      },
      () => {
        setGeoError('Localisation refusée ou indisponible')
        setGeoLoading(false)
      }
    )
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      setResult(await predict(form))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur')
    } finally {
      setLoading(false)
    }
  }

  if (result) {
    return <ResultPage result={result} onBack={() => setResult(null)} backLabel="Nouvelle prédiction" />
  }

  return (
    <div className="min-h-full flex flex-col bg-[#f0f2f5] -mt-8">
      <div className="px-5 pb-3">
        <p className="text-slate-400 text-sm">Renseignez les capteurs actuels</p>
      </div>

      <div className="flex-1 px-4 pt-3">
        {/* Pump selector */}
        <div className="bg-white rounded-2xl shadow-sm p-4 mb-3">
          <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3">État de la pompe</p>
          <div className="flex gap-3">
            {[{ v: 0, l: 'OFF', desc: 'Pompe inactive' }, { v: 1, l: 'ON', desc: 'Pompe active' }].map(({ v, l, desc }) => (
              <button
                key={v}
                type="button"
                onClick={() => setForm(f => ({ ...f, pump_on: v }))}
                className={`flex-1 py-3 rounded-xl text-sm font-semibold border-2 transition-all ${
                  form.pump_on === v
                    ? v === 1
                      ? 'bg-[#01623a] border-[#01623a] text-white'
                      : 'bg-slate-800 border-slate-800 text-white'
                    : 'bg-slate-50 border-transparent text-slate-400'
                }`}
              >
                <p>{l}</p>
                <p className={`text-[10px] mt-0.5 ${form.pump_on === v ? 'text-white/70' : 'text-slate-300'}`}>{desc}</p>
              </button>
            ))}
          </div>
        </div>

        {/* Fields */}
        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="bg-white rounded-2xl shadow-sm overflow-hidden">
            <p className="text-xs font-bold text-slate-400 uppercase tracking-widest px-4 pt-4 pb-2">Capteurs IoT</p>
            {FIELDS.slice(0, 3).map(({ key, label, unit, icon: Icon, step, min, max }, idx) => (
              <div
                key={key}
                className={`flex items-center justify-between px-4 py-3 ${
                  idx < 2 ? 'border-b border-slate-50' : ''
                }`}
              >
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 bg-slate-50 rounded-xl flex items-center justify-center">
                    <Icon className="w-4 h-4 text-slate-400" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-slate-700">{label}</p>
                    <p className="text-[10px] text-slate-400">{unit}</p>
                  </div>
                </div>
                <input
                  type="number"
                  step={step}
                  min={min}
                  max={max}
                  value={form[key as keyof typeof form]}
                  onChange={e => set(key, e.target.value)}
                  required
                  className="w-24 text-right text-sm font-semibold text-slate-800 bg-slate-50 rounded-xl px-3 py-2 border-0 outline-none focus:ring-2 focus:ring-[#01623a]/20"
                />
              </div>
            ))}
          </div>

          {/* Location */}
          <div className="bg-white rounded-2xl shadow-sm overflow-hidden">
            <div className="flex items-center justify-between px-4 pt-4 pb-2">
              <p className="text-xs font-bold text-slate-400 uppercase tracking-widest">Localisation (météo API)</p>
              <button
                type="button"
                onClick={getLocation}
                disabled={geoLoading}
                className="flex items-center gap-1.5 text-xs font-semibold text-[#01623a] bg-[#01623a]/10 rounded-lg px-2.5 py-1.5 active:scale-95 transition-transform disabled:opacity-60"
              >
                {geoLoading
                  ? <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  : <LocateFixed className="w-3.5 h-3.5" />}
                {geoLoading ? 'Localisation…' : 'Ma position'}
              </button>
            </div>
            {geoError && (
              <p className="text-[11px] text-red-500 px-4 pb-2">{geoError}</p>
            )}
            {FIELDS.slice(3).map(({ key, label, unit, icon: Icon, step, min, max }, idx) => (
              <div
                key={key}
                className={`flex items-center justify-between px-4 py-3 ${idx === 0 ? 'border-b border-slate-50' : ''}`}
              >
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 bg-slate-50 rounded-xl flex items-center justify-center">
                    <Icon className="w-4 h-4 text-slate-400" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-slate-700">{label}</p>
                    <p className="text-[10px] text-slate-400">{unit}</p>
                  </div>
                </div>
                <input
                  type="number"
                  step={step}
                  min={min}
                  max={max}
                  value={form[key as keyof typeof form]}
                  onChange={e => set(key, e.target.value)}
                  required
                  className="w-28 text-right text-sm font-semibold text-slate-800 bg-slate-50 rounded-xl px-3 py-2 border-0 outline-none focus:ring-2 focus:ring-[#01623a]/20"
                />
              </div>
            ))}
          </div>

          {error && (
            <div className="flex items-center gap-2 bg-red-50 border border-red-100 rounded-2xl p-4">
              <AlertCircle className="w-4 h-4 text-red-500 shrink-0" />
              <p className="text-sm text-red-600">{error}</p>
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full bg-[#01623a] text-white font-semibold p-4 rounded-2xl flex items-center justify-center gap-2 active:scale-95 transition-transform disabled:opacity-60"
          >
            {loading ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" />
                Analyse LSTM en cours…
              </>
            ) : (
              <>
                <Droplets className="w-5 h-5" />
                Prédire l'irrigation
                <ChevronRight className="w-4 h-4 ml-auto" />
              </>
            )}
          </button>
        </form>

        {/* Loading overlay */}
        {loading && (
          <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center">
            <div className="bg-white rounded-3xl p-8 mx-6 flex flex-col items-center gap-4 shadow-2xl">
              <div className="relative">
                <div className="w-16 h-16 rounded-full border-4 border-[#01623a]/20 border-t-[#01623a] animate-spin" />
                <Droplets className="w-6 h-6 text-[#01623a] absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2" />
              </div>
              <div className="text-center">
                <p className="font-semibold text-slate-800">Analyse en cours</p>
                <p className="text-sm text-slate-400 mt-1">Modèle LSTM hybride…</p>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
