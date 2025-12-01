'use client';

import { useState, useEffect } from 'react';
import axios from 'axios';
import dynamic from 'next/dynamic';
import { Calendar, RefreshCw, Wind, MapPin, Activity, Navigation, Info } from 'lucide-react';
import clsx from 'clsx';
import HealthRecommendations from './components/HealthRecommendations';
import ModelManager from './components/ModelManager';
import LanguageToggle from './components/LanguageToggle';
import VoiceAssistant from './components/VoiceAssistant';
import ReportPollution from './components/ReportPollution';
import Chatbot from './components/Chatbot';
import { translations } from './locales';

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
  const [demoMode, setDemoMode] = useState(false);
  const [language, setLanguage] = useState('en');
  const t = translations[language as keyof typeof translations];

  useEffect(() => {
    fetchData();
  }, [demoMode]);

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
      const response = await axios.get(`/api/forecast?demo=${demoMode}`);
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
            <span className="text-xs px-2 py-1 bg-blue-100 text-blue-700 rounded-full">v2.0</span>
          </div>
          <div className="flex items-center gap-4">
            <LanguageToggle language={language} setLanguage={setLanguage} />

            <div className="flex items-center gap-2">
                <span className="text-sm font-medium text-gray-700">{t.demoMode}</span>
                <button
                    onClick={() => setDemoMode(!demoMode)}
                    className={clsx(
                        "w-12 h-6 rounded-full p-1 transition-colors",
                        demoMode ? "bg-blue-600" : "bg-gray-300"
                    )}
                >
                    <div className={clsx(
                        "w-4 h-4 bg-white rounded-full shadow-sm transform transition-transform",
                        demoMode ? "translate-x-6" : "translate-x-0"
                    )} />
                </button>
            </div>

            <button
              onClick={fetchData}
              className="p-2 rounded-full hover:bg-slate-100 transition-colors"
              title="Refresh Data"
            >
              <RefreshCw className={clsx("h-5 w-5 text-slate-500", loading && "animate-spin")} />
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">

        {loading && data.length === 0 ? (
          <div className="flex justify-center items-center h-64">
             <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">

                {/* Sidebar / Controls */}
                <div className="lg:col-span-1 space-y-6">

                {/* Time Selection Card */}
                <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
                    <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center gap-2">
                            <Calendar className="h-5 w-5 text-blue-600" />
                            <h2 className="text-lg font-semibold text-slate-800">{t.forecastTime}</h2>
                        </div>
                        <VoiceAssistant
                            text={`Average air quality is ${stats.avg.toFixed(1)} micrograms per cubic meter. Max is ${stats.max.toFixed(1)}.`}
                            lang={language}
                        />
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
                        <h2 className="text-lg font-semibold text-slate-800">{t.regionalStats}</h2>
                    </div>

                    <div className="grid grid-cols-2 gap-4">
                        <div className="p-4 bg-slate-50 rounded-xl">
                            <p className="text-sm text-slate-500 mb-1">{t.avgPM25}</p>
                            <p className="text-2xl font-bold text-slate-800">{stats.avg.toFixed(1)}</p>
                            <span className="text-xs text-slate-400">µg/m³</span>
                        </div>
                        <div className="p-4 bg-slate-50 rounded-xl">
                            <p className="text-sm text-slate-500 mb-1">{t.maxPM25}</p>
                            <p className="text-2xl font-bold text-slate-800">{stats.max.toFixed(1)}</p>
                            <span className="text-xs text-slate-400">µg/m³</span>
                        </div>
                        <div className="p-4 bg-slate-50 rounded-xl col-span-2 flex items-center justify-between">
                            <div>
                                <p className="text-sm text-slate-500 mb-1">{t.dataPoints}</p>
                                <p className="text-xl font-bold text-slate-800">{stats.count}</p>
                            </div>
                            <MapPin className="h-8 w-8 text-slate-200" />
                        </div>
                    </div>
                </div>

                {/* Model Manager */}
                <ModelManager lang={language} />
                </div>

                {/* Map Area */}
                <div className="lg:col-span-2 flex flex-col gap-6">
                    <div className="h-[500px] bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden relative">
                        <Map data={currentData} />

                        <div className="absolute top-4 right-4 bg-white/90 backdrop-blur-sm p-3 rounded-lg shadow-lg z-[1000] flex flex-col gap-2">
                            <div className="flex items-center gap-2 text-sm font-bold text-blue-700">
                                <Navigation size={16} /> {t.cleanRoute}
                            </div>
                             <div className="flex flex-col gap-1 text-xs">
                                <input type="text" placeholder={t.startPoint} className="border p-1 rounded" />
                                <input type="text" placeholder={t.endPoint} className="border p-1 rounded" />
                                <button className="bg-blue-600 text-white p-1 rounded hover:bg-blue-700">{t.findRoute}</button>
                            </div>
                            <div className="text-xs text-gray-500 w-48 mt-1">
                                {t.pathAnalysis}
                            </div>
                            <div className="h-1 w-full bg-gradient-to-r from-green-500 to-red-500 rounded-full"></div>
                        </div>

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

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                        <HealthRecommendations pm25={stats.avg} lang={language} />

                        {/* Explainable AI Section */}
                        <div className="bg-white p-6 rounded-lg shadow-lg">
                            <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
                                <Info className="text-blue-500" /> {t.explainableAI}
                            </h2>
                            <p className="text-gray-600 mb-4">{t.whyHigh}</p>
                            <ul className="list-disc pl-5 space-y-2 text-gray-700">
                                <li><strong>{t.reason1.split(':')[0]}:</strong>{t.reason1.split(':')[1]}</li>
                                <li><strong>{t.reason2.split(':')[0]}:</strong>{t.reason2.split(':')[1]}</li>
                            </ul>
                            <div className="mt-4 text-xs text-gray-400 text-right">Based on SHAP value analysis</div>
                        </div>
                    </div>

                    <ReportPollution lang={language} />
                </div>

            </div>
            <Chatbot stats={stats} lang={language} />
          </>
        )}
      </main>
    </div>
  );
}
