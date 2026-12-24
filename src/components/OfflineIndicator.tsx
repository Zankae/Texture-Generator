import React from 'react';
import { WifiOff } from 'lucide-react';
import { useOnlineStatus } from '../hooks/useOnlineStatus';

export const OfflineIndicator: React.FC = () => {
  const isOnline = useOnlineStatus();

  if (isOnline) return null;

  return (
    <div className="fixed bottom-16 left-3 z-50 flex items-center gap-1.5 rounded-lg border border-[#d4a64a]/40 bg-[#17150d]/95 px-2.5 py-1 text-[11px] font-medium text-[#e7c675] shadow-lg backdrop-blur-md lg:bottom-3">
      <WifiOff className="h-3.5 w-3.5 shrink-0" />
      <span>Offline</span>
    </div>
  );
};
