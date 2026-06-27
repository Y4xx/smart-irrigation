const BASE = '/api'

export interface PredictInput {
  temperature: number
  humidity: number
  water_level: number
  pump_on: number
  lat: number
  lon: number
  soil_moisture_approx?: number
  soil_ph_approx?: number
}

export interface PredictOutput {
  id: number
  water_quantity_optimal_l: number
  hours_until_irrigation: number
  irrigation_duration_min: number
  future_water_consumption_l: number
  timestamp: string
  inputs: PredictInput
}

export async function predict(inputs: PredictInput): Promise<PredictOutput> {
  const res = await fetch(`${BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(inputs),
  })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getHistory(): Promise<PredictOutput[]> {
  const res = await fetch(`${BASE}/history`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getHistoryItem(id: number): Promise<PredictOutput> {
  const res = await fetch(`${BASE}/history/${id}`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}
