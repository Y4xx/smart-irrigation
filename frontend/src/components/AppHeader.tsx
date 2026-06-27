import { Bell, Leaf } from 'lucide-react'
import { useState } from 'react'

interface Props {
  name?: string
}

export default function AppHeader({ name = 'Yassine OUJAMA' }: Props) {
  const [notif] = useState(true)

  return (
    <div className="flex items-center justify-between px-5 pt-8 pb-4 bg-[#f0f2f5]">
      <div>
        <p className="text-slate-500 text-sm">👋 Bonjour,</p>
        <p className="text-slate-900 text-xl font-bold">{name} <span className="text-slate-900">!</span></p>
      </div>

      <div className="flex items-center gap-3">
        {/* Bell */}
        <div className="relative">
          <button className="w-10 h-10 bg-slate-50 rounded-full flex items-center justify-center">
            <Bell className="w-5 h-5 text-slate-600" strokeWidth={1.8} />
          </button>
          {notif && (
            <span className="absolute top-1.5 right-1.5 w-2 h-2 bg-red-500 rounded-full border-2 border-white" />
          )}
        </div>

        {/* Avatar */}
        <div className="w-10 h-10 rounded-full bg-[#1B4F72] flex items-center justify-center shadow-sm">
          <Leaf className="w-5 h-5 text-white" />
        </div>
      </div>
    </div>
  )
}
