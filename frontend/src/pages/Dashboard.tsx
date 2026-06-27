import { useEffect, useState } from 'react'
import { Droplets, Timer, Thermometer, AlertCircle, TrendingUp, Activity } from 'lucide-react'
import { Skeleton } from '@/components/ui/skeleton'
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, BarChart, Bar,
} from 'recharts'
import { getHistory, type PredictOutput } from '@/lib/api'

function KpiCard({ icon: Icon, label, value, sub, accent }: {
  icon: React.ElementType; label: string; value: string; sub: string; accent: string
}) {
  return (
    <div className="bg-white rounded-2xl shadow-sm p-4 flex flex-col gap-2">
      <div className={`w-8 h-8 rounded-xl flex items-center justify-center`} style={{ backgroundColor: `${accent}18` }}>
        <Icon className="w-4 h-4" style={{ color: accent }} />
      </div>
      <div>
        <p className="text-[11px] text-slate-400 font-medium">{label}</p>
        <p className="text-xl font-bold text-slate-800 mt-0.5">{value}</p>
        <p className="text-[10px] text-slate-400 mt-0.5">{sub}</p>
      </div>
    </div>
  )
}

export default function Dashboard() {
  const [history, setHistory] = useState<PredictOutput[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    getHistory()
      .then(setHistory)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="min-h-full bg-[#f0f2f5] px-4 pt-3 space-y-3">
        <Skeleton className="h-32 rounded-2xl" />
        <div className="grid grid-cols-2 gap-3">
          {[...Array(4)].map((_, i) => <Skeleton key={i} className="h-24 rounded-2xl" />)}
        </div>
        <Skeleton className="h-52 rounded-2xl" />
        <Skeleton className="h-52 rounded-2xl" />
      </div>
    )
  }

  const n = history.length
  const last = history[n - 1]

  if (!n) {
    return (
      <div className="min-h-full bg-[#f0f2f5] flex flex-col">
        <div className="flex-1 px-4 pt-3">
          {error && (
            <div className="flex items-center gap-2 bg-red-50 border border-red-100 rounded-2xl p-4 mb-3">
              <AlertCircle className="w-4 h-4 text-red-500 shrink-0" />
              <p className="text-sm text-red-600">{error}</p>
            </div>
          )}
          <div className="bg-white rounded-2xl shadow-sm p-10 flex flex-col items-center gap-3 text-center">
            <div className="w-14 h-14 bg-slate-50 rounded-full flex items-center justify-center">
              <Activity className="w-7 h-7 text-slate-300" />
            </div>
            <p className="font-semibold text-slate-600">Aucune donnée</p>
            <p className="text-sm text-slate-400">Faites des prédictions pour voir les statistiques</p>
          </div>
        </div>
      </div>
    )
  }

  const avgWater = history.reduce((s, h) => s + h.water_quantity_optimal_l, 0) / n
  const avgDuration = history.reduce((s, h) => s + h.irrigation_duration_min, 0) / n
  const avgTemp = history.reduce((s, h) => s + h.inputs.temperature, 0) / n
  const urgentCount = history.filter(h => h.hours_until_irrigation <= 0.5).length

  const timeData = history.slice(-20).map((h, i) => ({
    i: i + 1,
    eau: +h.water_quantity_optimal_l.toFixed(1),
    duree: +h.irrigation_duration_min.toFixed(1),
    temp: +h.inputs.temperature.toFixed(1),
    niveau: +h.inputs.water_level.toFixed(1),
  }))

  const levelBuckets = { '0–25': 0, '25–50': 0, '50–75': 0, '75–100': 0 }
  history.forEach(h => {
    const lv = h.inputs.water_level
    if (lv < 25) levelBuckets['0–25']++
    else if (lv < 50) levelBuckets['25–50']++
    else if (lv < 75) levelBuckets['50–75']++
    else levelBuckets['75–100']++
  })
  const levelData = Object.entries(levelBuckets).map(([range, count]) => ({ range, count }))

  return (
    <div className="min-h-full bg-[#f0f2f5] flex flex-col -mt-8">
      {/* Dark hero — last prediction */}
      <div className="bg-[#01623a] mx-4 rounded-2xl px-5 pt-5 pb-6 mb-1">
        {/* <p className="text-white/80 text-xs uppercase tracking-widest mb-3">Dernière prédiction</p> */}
        {last && (
          <div>
            <div className="flex items-start justify-between mb-1">
              <p className="text-white/80 text-xs uppercase tracking-widest mb-3">Dernière prédiction</p>
              <p className="text-white/80 text-[10px]">
                {new Date(last.timestamp).toLocaleString('fr-FR', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })}
              </p>
            </div>
            <div className="flex items-end gap-2">
              <p className="text-white text-3xl font-bold">{last.water_quantity_optimal_l.toFixed(1)}</p>
              <p className="text-white/80 text-base mb-0.5">L</p>
              <div className={`ml-auto flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold ${last.hours_until_irrigation <= 0.5
                ? 'bg-red-500 text-white'
                : 'bg-emerald-500/20 text-emerald-400'
                }`}>
                <TrendingUp className="w-3 h-3" />
                {last.hours_until_irrigation <= 0.5 ? 'Urgent' : `+${last.irrigation_duration_min.toFixed(1)} min`}
              </div>
            </div>
            <p className="text-white/50 text-xs mt-1">
              T°: {last.inputs.temperature}°C · Niveau: {last.inputs.water_level}%
            </p>
          </div>
        )}
        {!last && (
          <p className="text-white/40 text-sm">Aucune prédiction enregistrée</p>
        )}
      </div>

      <div className="flex-1 px-4 mt-3 space-y-3">
        {/* KPIs */}
        <div className="grid grid-cols-2 gap-3">
          <KpiCard icon={Droplets} label="Eau moy / prédiction" value={`${avgWater.toFixed(1)} L`} sub={`${n} prédictions`} accent="#01623a" />
          <KpiCard icon={Timer} label="Durée moy irrigation" value={`${avgDuration.toFixed(1)} min`} sub="Estimation pompe 8L/min" accent="#ea580c" />
          <KpiCard icon={Thermometer} label="Température moyenne" value={`${avgTemp.toFixed(1)} °C`} sub="Toutes prédictions" accent="#dc2626" />
          <KpiCard icon={AlertCircle} label="Alertes urgentes" value={`${urgentCount}`} sub={`${((urgentCount / n) * 100).toFixed(0)}% du total`} accent="#7c3aed" />
        </div>

        {/* Line chart: water + duration */}
        <div className="bg-white rounded-2xl shadow-sm p-4">
          <p className="text-xs font-bold text-slate-700 mb-0.5">Eau & Durée d'irrigation</p>
          <p className="text-[10px] text-slate-400 mb-3">20 dernières prédictions</p>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={timeData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f8fafc" />
              <XAxis dataKey="i" tick={{ fontSize: 9 }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 9 }} tickLine={false} axisLine={false} width={28} />
              <Tooltip contentStyle={{ fontSize: 11, borderRadius: 12, border: 'none', boxShadow: '0 4px 20px rgba(0,0,0,0.1)' }} />
              <Line type="monotone" dataKey="eau" name="Eau (L)" stroke="#01623a" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="duree" name="Durée (min)" stroke="#ea580c" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Line chart: temp + level */}
        <div className="bg-white rounded-2xl shadow-sm p-4">
          <p className="text-xs font-bold text-slate-700 mb-0.5">Température & Niveau réservoir</p>
          <p className="text-[10px] text-slate-400 mb-3">20 dernières prédictions</p>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={timeData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f8fafc" />
              <XAxis dataKey="i" tick={{ fontSize: 9 }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 9 }} tickLine={false} axisLine={false} width={28} />
              <Tooltip contentStyle={{ fontSize: 11, borderRadius: 12, border: 'none', boxShadow: '0 4px 20px rgba(0,0,0,0.1)' }} />
              <Line type="monotone" dataKey="temp" name="Temp (°C)" stroke="#dc2626" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="niveau" name="Niveau (%)" stroke="#16a34a" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Bar chart: water level distribution */}
        <div className="bg-white rounded-2xl shadow-sm p-4 mb-3">
          <p className="text-xs font-bold text-slate-700 mb-0.5">Distribution — Niveau réservoir</p>
          <p className="text-[10px] text-slate-400 mb-3">Répartition des niveaux à la prédiction</p>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={levelData} barSize={32}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f8fafc" />
              <XAxis dataKey="range" tick={{ fontSize: 9 }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 9 }} tickLine={false} axisLine={false} allowDecimals={false} width={24} />
              <Tooltip contentStyle={{ fontSize: 11, borderRadius: 12, border: 'none', boxShadow: '0 4px 20px rgba(0,0,0,0.1)' }} />
              <Bar dataKey="count" name="Prédictions" fill="#01623a" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
