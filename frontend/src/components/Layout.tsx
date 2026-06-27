import { NavLink, Outlet } from 'react-router-dom'
import { Droplets, BarChart3, History } from 'lucide-react'
import { cn } from '@/lib/utils'
import AppHeader from './AppHeader'

export default function Layout() {
  return (
    <div className="min-h-screen bg-[#f0f2f5] flex flex-col max-w-md mx-auto relative">
      {/* Page content */}
      <div className="flex-1 overflow-auto pb-24">
        {/* Fixed header — sticks to top of the scroll container */}
        <div className="fixed top-0 left-1/2 -translate-x-1/2 w-full max-w-md border-b border-gray-100 z-50">
          <AppHeader />
        </div>
        <div className="pt-32">
          <Outlet />
        </div>
      </div>

      {/* Bottom Navigation */}
      <nav className="fixed bottom-0 left-1/2 -translate-x-1/2 w-full max-w-md bg-white border-t border-gray-100 shadow-[0_-4px_20px_rgba(0,0,0,0.08)] z-50">
        <div className="flex items-end justify-around px-6 pt-3 pb-5">
          {/* Prédiction */}
          <NavLink
            to="/predict"
            className={({ isActive }) =>
              cn('flex flex-col items-center gap-1 transition-all', isActive ? 'text-[#01623a]' : 'text-gray-400')
            }
          >
            {({ isActive }) => (
              <>
                <Droplets className={cn('w-5 h-5', isActive && 'fill-[#01623a]/20')} />
                <span className="text-[10px] font-medium">Prédiction</span>
                {isActive && <div className="w-4 h-0.5 rounded-full bg-[#01623a] -mt-0.5" />}
              </>
            )}
          </NavLink>

          {/* Dashboard — centre circle */}
          <NavLink
            to="/"
            end
            className="flex flex-col items-center gap-1 -mt-6 transition-all"
          >
            {({ isActive }) => (
              <div className={cn(
                'w-14 h-14 rounded-full flex items-center justify-center shadow-lg transition-all',
                isActive ? 'bg-[#01623a] scale-105' : 'bg-[#01623a]/90'
              )}>
                <BarChart3 className="w-6 h-6 text-white" />
              </div>
            )}
          </NavLink>

          {/* Historique */}
          <NavLink
            to="/history"
            className={({ isActive }) =>
              cn('flex flex-col items-center gap-1 transition-all', isActive ? 'text-[#01623a]' : 'text-gray-400')
            }
          >
            {({ isActive }) => (
              <>
                <History className={cn('w-5 h-5', isActive && 'fill-[#01623a]/10')} />
                <span className="text-[10px] font-medium">Historique</span>
                {isActive && <div className="w-4 h-0.5 rounded-full bg-[#01623a] -mt-0.5" />}
              </>
            )}
          </NavLink>
        </div>
      </nav>
    </div>
  )
}
