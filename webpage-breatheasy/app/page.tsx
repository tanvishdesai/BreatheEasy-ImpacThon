'use client';

import { useState, useEffect } from 'react';
import axios from 'axios';
import dynamic from 'next/dynamic';
import { Calendar, RefreshCw, Wind, MapPin, Activity } from 'lucide-react';
import clsx from 'clsx';

// Dynamic import for Map component to avoid SSR issues with Leaflet
const Map = dynamic(() => import('./components/Map'), { ssr: false });

interface ForecastData {
  utc_date: string;
  latitude: number;
  longitude: number;
  cams_pm25: number;
  corrected_pm25: number;
  delta_pred: number;
}

export default function Dashboard() {
  const [data, setData] = useState<ForecastData[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedTime, setSelectedTime] = useState<string>('');
  const [availableTimes, setAvailableTimes] = useState<string[]>([]);
  const [currentData, setCurrentData] = useState<ForecastData[]>([]);

  useEffect(() => {
    fetchData();
  }, []);

  useEffect(() => {
    if (selectedTime && data.length > 0) {
      // Filter data for the selected time
      // The timestamp format from backend is likely ISO string or similar.
      // The dashboard code used: `pd.to_datetime`.
      // Let's assume exact match string for now or match up to minute.

      const filtered = data.filter(d => d.utc_date === selectedTime);
      setCurrentData(filtered);
    }
  }, [selectedTime, data]);

  const fetchData = async () => {
    try {
      const response = await axios.get('http://localhost:5000/api/forecast');
      const allData: ForecastData[] = response.data;

      setData(allData);

      // Extract unique times
      const times = Array.from(new Set(allData.map(d => d.utc_date))).sort();
      setAvailableTimes(times);

      if (times.length > 0) {
        setSelectedTime(times[0]);
      }

      setLoading(false);
    } catch (error) {
      console.error("Error fetching data:", error);
      setLoading(false);
    }
  };

  const calculateStats = (data: ForecastData[]) => {
    if (data.length === 0) return { avg: 0, max: 0, count: 0 };
    const values = data.map(d => d.corrected_pm25);
    const sum = values.reduce((a, b) => a + b, 0);
    const max = Math.max(...values);
    return {
      avg: sum / data.length,
      max: max,
      count: data.length
    };
  };

  const stats = calculateStats(currentData);

  // Function to format date for display
  const formatDate = (dateStr: string) => {
    if (!dateStr) return '';
    try {
        const date = new Date(dateStr);
        return date.toLocaleString();
    } catch(e) {
        return dateStr;
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans">
      {/* Header */}
      <header className="bg-white shadow-sm sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Wind className="h-8 w-8 text-blue-600" />
            <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-600 to-cyan-500 bg-clip-text text-transparent">
              BreatheEasy
            </h1>
          </div>
          <div className="flex items-center gap-4">
            <button
              onClick={fetchData}
              className="p-2 rounded-full hover:bg-slate-100 transition-colors"
              title="Refresh Data"
            >
              <RefreshCw className={clsx("h-5 w-5 text-slate-500", loading && "animate-spin")} />
            </button>
            <div className="hidden md:flex items-center gap-2 text-sm text-slate-500">
                <span className="flex items-center gap-1"><div className="w-3 h-3 rounded-full bg-green-500"></div> Good</span>
                <span className="flex items-center gap-1"><div className="w-3 h-3 rounded-full bg-yellow-400"></div> Moderate</span>
                <span className="flex items-center gap-1"><div className="w-3 h-3 rounded-full bg-orange-500"></div> Unhealthy</span>
                <span className="flex items-center gap-1"><div className="w-3 h-3 rounded-full bg-red-600"></div> Hazardous</span>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">

        {loading && data.length === 0 ? (
          <div className="flex justify-center items-center h-64">
             <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">

            {/* Sidebar / Controls */}
            <div className="lg:col-span-1 space-y-6">

              {/* Time Selection Card */}
              <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
                <div className="flex items-center gap-2 mb-4">
                  <Calendar className="h-5 w-5 text-blue-600" />
                  <h2 className="text-lg font-semibold text-slate-800">Forecast Time</h2>
                </div>

                <div className="mb-6">
                    <p className="text-3xl font-bold text-slate-800 mb-1">
                        {formatDate(selectedTime).split(',')[1]}
                    </p>
                    <p className="text-slate-500 font-medium">
                        {formatDate(selectedTime).split(',')[0]}
                    </p>
                </div>

                <div className="space-y-2">
                  <label className="text-sm font-medium text-slate-700">Select Timepoint</label>
                  <input
                    type="range"
                    min="0"
                    max={availableTimes.length - 1}
                    value={availableTimes.indexOf(selectedTime)}
                    onChange={(e) => setSelectedTime(availableTimes[parseInt(e.target.value)])}
                    className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
                  />
                  <div className="flex justify-between text-xs text-slate-400">
                    <span>Start</span>
                    <span>End</span>
                  </div>
                </div>
              </div>

              {/* Stats Card */}
              <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
                 <div className="flex items-center gap-2 mb-4">
                  <Activity className="h-5 w-5 text-blue-600" />
                  <h2 className="text-lg font-semibold text-slate-800">Regional Statistics</h2>
                </div>

                <div className="grid grid-cols-2 gap-4">
                    <div className="p-4 bg-slate-50 rounded-xl">
                        <p className="text-sm text-slate-500 mb-1">Avg PM2.5</p>
                        <p className="text-2xl font-bold text-slate-800">{stats.avg.toFixed(1)}</p>
                        <span className="text-xs text-slate-400">µg/m³</span>
                    </div>
                    <div className="p-4 bg-slate-50 rounded-xl">
                        <p className="text-sm text-slate-500 mb-1">Max PM2.5</p>
                        <p className="text-2xl font-bold text-slate-800">{stats.max.toFixed(1)}</p>
                        <span className="text-xs text-slate-400">µg/m³</span>
                    </div>
                     <div className="p-4 bg-slate-50 rounded-xl col-span-2 flex items-center justify-between">
                        <div>
                            <p className="text-sm text-slate-500 mb-1">Data Points</p>
                            <p className="text-xl font-bold text-slate-800">{stats.count}</p>
                        </div>
                        <MapPin className="h-8 w-8 text-slate-200" />
                    </div>
                </div>
              </div>
            </div>

            {/* Map Area */}
            <div className="lg:col-span-2 h-[600px] bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden relative">
                 <Map data={currentData} />

                 <div className="absolute bottom-4 right-4 bg-white/90 backdrop-blur-sm p-3 rounded-lg shadow-lg text-xs z-[1000]">
                    <div className="font-semibold mb-2">PM2.5 Levels (µg/m³)</div>
                    <div className="space-y-1">
                        <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-green-500"></div> 0 - 50 (Good)</div>
                        <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-yellow-400"></div> 51 - 100 (Moderate)</div>
                        <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-orange-500"></div> 101 - 150 (Unhealthy for Sensitive)</div>
                        <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-red-600"></div> 151 - 250 (Unhealthy)</div>
                        <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-purple-600"></div> 250+ (Hazardous)</div>
                    </div>
                 </div>
            </div>

          </div>
        )}
      </main>
    </div>
  );
}
